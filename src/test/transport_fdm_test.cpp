#include "cfd/debug/tictoc.hpp"
#include "cfd/grid/grid1d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/csrmat.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd26_test.hpp"
#include <ranges>

using namespace cfd;

namespace {

class ATestTransport1Worker {
public:
    virtual ~ATestTransport1Worker() {}

    static double init_solution(double x) {
        // return (x >= -0.1 && x <= 0.1) ? 1.0 : 0.0;
        constexpr double sigma = 0.1;
        return exp(-x * x / sigma / sigma);
    }
    double exact_solution(double x) const {
        return init_solution(x - time_);
    }

    ATestTransport1Worker(size_t n_cells, double tau)
        : grid_(0, 1, n_cells), h_(1.0 / static_cast<double>(n_cells)), tau_(tau), u_(grid_.n_points()) {
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            u_[i] = init_solution(grid_.point(i).x);
        }
    }

    void step() {
        time_ += tau_;
        impl_step();
    }

    void save_vtk(const std::string& filename) {
        // save grid
        grid_.save_vtk(filename);

        // save numerical solution
        VtkUtils::add_point_data(u_, "numerical", filename);

        // save exact solution
        std::vector<double> exact(grid_.n_points());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            exact[i] = exact_solution(grid_.point(i).x);
        }
        VtkUtils::add_point_data(exact, "exact", filename);
    }

    double current_time() const {
        return time_;
    }

    double compute_norm2() {
        std::vector<double> diff(u_.size());
        for (size_t i = 0; i < grid_.n_points(); ++i) {
            diff[i] = u_[i] - exact_solution(grid_.point(i).x);
        }
        return compute_norm2(diff);
    }

    double compute_norm2(const std::vector<double>& v) {
        // weights
        std::vector<double> w(grid_.n_points(), h_);
        w.front() = w.back() = h_ / 2;

        // sum
        double sum = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            sum += w[i] * v[i] * v[i];
        }

        double len = grid_.point(grid_.n_points() - 1).x - grid_.point(0).x;
        return std::sqrt(sum / len);
    }

protected:
    Grid1D grid_;
    const double h_;
    const double tau_;
    std::vector<double> u_;
    double time_ = 0;

private:
    virtual void impl_step() = 0;
};

enum class Limiter {
    UPWIND,
    CENTRAL,
    MINMOD,
    SUPERBEE
};

template<Limiter L>
double limiter([[maybe_unused]] double r) {
    if constexpr (L == Limiter::UPWIND) {
        return 0.0;
    } else if constexpr (L == Limiter::CENTRAL) {
        return 1.0;
    } else if constexpr (L == Limiter::MINMOD) {
        return std::max(0.0, std::min(1.0, r));
    } else if constexpr (L == Limiter::SUPERBEE) {
        return std::max(std::max(0.0, std::min(2.0, r)), std::min(1.0, 2.0 * r));
    } else {
        static_assert(false);
    }
}

} // namespace

///////////////////////////////////////////////////////////////////////////////
// Explicit transport 1D solver
///////////////////////////////////////////////////////////////////////////////

struct TridiagMatrix {
    size_t size;
    std::vector<double> lower; // size N
    std::vector<double> main;  // size N
    std::vector<double> upper; // size N

    TridiagMatrix(size_t n) : size(n), lower(size, 0.0), main(size, 0.0), upper(size, 0.0) {}

    std::vector<double> mult_vec(const std::vector<double>& x) const {
        const size_t n = x.size();
        std::vector<double> r(n);

        r[0] = main[0] * x[0] + upper[0] * x[1];
        for (size_t i = 1; i < n - 1; ++i) {
            r[i] = lower[i] * x[i - 1] + main[i] * x[i] + upper[i] * x[i + 1];
        }
        r[n - 1] = lower[n - 1] * x[n - 2] + main[n - 1] * x[n - 1];

        return r;
    }

    double mult_vec_p(size_t i, const std::vector<double>& x) const {
        const size_t n = x.size();
        double val = main[i] * x[i];
        if (i > 0)
            val += lower[i] * x[i - 1];
        if (i < n - 1)
            val += upper[i] * x[i + 1];
        return val;
    }

    static TridiagMatrix sum(double a, double b, const TridiagMatrix& A, const TridiagMatrix& B) {
        TridiagMatrix r(A.size);

        for (size_t i = 0; i < A.size; ++i) {
            r.lower[i] = a * A.lower[i] + b * B.lower[i];
            r.main[i] = a * A.main[i] + b * B.main[i];
            r.upper[i] = a * A.upper[i] + b * B.upper[i];
        }

        return r;
    }
};

namespace {

template<Limiter L>
class TestTransport1WorkerExplicit : public ATestTransport1Worker {
    constexpr static double SLOPE_RATIO_EPS = 1e-12;

public:
    TestTransport1WorkerExplicit(size_t n_cells, double tau) : ATestTransport1Worker(n_cells, tau) {}

private:
    void impl_step() override {
        std::vector<double> fp(grid_.n_points(), 0.0);
        for (size_t i = 0; i < fp.size(); ++i) {
            // slope ratio
            double den = u_[i + 1] - u_[i];
            if (std::abs(den) < SLOPE_RATIO_EPS) {
                den = SLOPE_RATIO_EPS;
            }
            double r = (i == 0) ? 0 : (u_[i] - u_[i - 1]) / den;
            // Limiter
            double P = limiter<L>(r);

            // Low and High fluxes
            double fl = 1.0 * u_[i];
            double fh = 1.0 * (u_[i] + u_[i + 1]) / 2.0;

            // Tvd flux
            fp[i] = fl + P * (fh - fl);
        }

        u_[0] = exact_solution(grid_.point(0).x);
        u_.back() = exact_solution(grid_.point(grid_.n_points() - 1).x);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            u_[i] = u_[i] - tau_ / h_ * (fp[i] - fp[i - 1]);
        }
    }
};

template<Limiter L>
class TestTransport1WorkerTheta : public ATestTransport1Worker {
    constexpr static double ITERATION_EPS = 1e-6;
    constexpr static size_t SOLVER_MAX_ITER = 100;
    constexpr static double SOLVER_EPS = 1e-8;
    constexpr static size_t MAX_ITER = 100;
    constexpr static double SLOPE_RATIO_EPS = 1e-12;

public:
    TestTransport1WorkerTheta(size_t n_cells, double tau, double theta)
        : ATestTransport1Worker(n_cells, tau), theta_(theta),
          is_theta_zero_(theta_ <= std::numeric_limits<double>::epsilon()),
          is_theta_not_one_(1.0 - theta_ > std::numeric_limits<double>::epsilon()), E_(init_build_e()),
          L_(init_build_l()), R1_(TridiagMatrix::sum(1.0, tau_ * (1 - theta_), E_, L_)), B_(init_build_b()),
          prev_antidiffusion_(build_antidiffusion(u_)) {
        correction_ = std::vector<double>(u_.size(), 0.0);
    }

private:
    const double theta_;
    const bool is_theta_zero_;
    const bool is_theta_not_one_;

    const TridiagMatrix E_;
    const TridiagMatrix L_;
    const TridiagMatrix R1_;

    const TridiagMatrix B_;
    mutable TridiagMatrix prev_antidiffusion_;

    std::vector<double> correction_;

    void impl_step() override {
        // right side
        std::vector<double> rhs = build_rhs(u_);

        double r;

        for (size_t iter = 0; iter < MAX_ITER; ++iter) {
            // left side
            TridiagMatrix lhs = build_lhs(u_);
            // residual and exit condition
            std::vector<double> residual = compute_residual(lhs, rhs, u_);
            r = compute_norm2(residual);
            if (r < ITERATION_EPS) {
                if (is_theta_zero_)
                    prev_antidiffusion_ = build_antidiffusion(u_);
                return;
            }
            // correction - Seidel
            for (size_t j = 0; j < u_.size(); ++j) {
                correction_[j] = residual[j];
            }
            for (size_t i = 0; i < 2; ++i) {
                for (size_t j = 0; j < u_.size(); ++j) {
                    correction_[j] += (residual[j] - B_.mult_vec_p(j, correction_)) / B_.main[j];
                }
            }
            for (size_t j = 0; j < u_.size(); ++j) {
                u_[j] = u_[j] + correction_[j];
            }
        }

        throw std::runtime_error("Max iteration reached with r = " + std::to_string(r));
    }

    TridiagMatrix init_build_e() const {
        TridiagMatrix e(grid_.n_points());

        for (size_t i = 0; i < e.size; ++i) {
            e.main[i] = 1.0;
        }
        return e;
    };

    TridiagMatrix init_build_l() const {
        TridiagMatrix l(grid_.n_points());

        for (size_t i = 1; i < l.size - 1; ++i) {
            l.main[i] = -1.0 / h_;
            l.lower[i] = 1.0 / h_;
        }

        return l;
    };

    TridiagMatrix init_build_b() const {
        auto b = TridiagMatrix::sum(1.0, -tau_ * theta_, E_, L_);
        // bc
        b.main[0] = 1;
        b.main[grid_.n_points() - 1] = 1;
        return b;
    };

    TridiagMatrix build_antidiffusion(const std::vector<double>& u) const {
        TridiagMatrix ad(grid_.n_points());

        // F(r)
        std::vector<double> lim_values(grid_.n_points(), 0.0);
        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            double denum = u[i + 1] - u[i];
            if (std::abs(denum) < SLOPE_RATIO_EPS) {
                denum = SLOPE_RATIO_EPS;
            }
            lim_values[i] = limiter<L>((u[i] - u[i - 1]) / denum);
        }

        for (size_t i = 1; i < grid_.n_points() - 1; ++i) {
            ad.lower[i] = -(lim_values[i - 1]) / 2.0 / h_;
            ad.main[i] = (lim_values[i] + lim_values[i - 1]) / 2.0 / h_;
            ad.upper[i] = -(lim_values[i]) / 2.0 / h_;
        }

        return ad;
    }

    std::vector<double> build_rhs(const std::vector<double>& u_old) const {
        TridiagMatrix r2 = E_;

        if (is_theta_not_one_) {
            r2 = TridiagMatrix::sum(1.0, tau_ * (1 - theta_), R1_, prev_antidiffusion_);
        }

        std::vector<double> ret = r2.mult_vec(u_old);
        // bc
        ret.front() = this->exact_solution(grid_.point(0).x);
        ret.back() = this->exact_solution(grid_.point(grid_.n_points() - 1).x);

        return ret;
    };

    TridiagMatrix build_lhs(const std::vector<double>& u) const {
        if (is_theta_zero_)
            return B_;

        prev_antidiffusion_ = build_antidiffusion(u);
        return TridiagMatrix::sum(1, -tau_ * theta_, B_, prev_antidiffusion_);
    }

    std::vector<double> compute_residual(const TridiagMatrix& lhs, const std::vector<double>& rhs,
                                         const std::vector<double>& u) const {
        std::vector<double> ret(u.size());
        std::ranges::transform(rhs, lhs.mult_vec(u), ret.begin(), [](double f, double au) { return f - au; });
        return ret;
    }
};

} // namespace

TEST_CASE("Transport 1D solver, explicit scheme", "[transport1-fdm-theta]") {
    std::cout << std::endl << "--- cfd_test [transport1-fdm-theta] --- " << std::endl;
    // parameters
    const double tend = 0.5;
    const double tau = 1e-4;
    const double save_tau = 0.05;

    auto compute = [&](ATestTransport1Worker& worker, std::string out_file) {
        // non-stationary saver
        std::unique_ptr<VtkUtils::TimeSeriesWriter> writer;
        if (!out_file.empty()) {
            writer = std::make_unique<VtkUtils::TimeSeriesWriter>(out_file);
            writer->set_time_step(save_tau);
            std::string out_filename = writer->add(0);
            worker.save_vtk(out_filename);
        }

        while (worker.current_time() < tend - 1e-6) {
            // solve problem
            worker.step();

            // export solution to vtk
            if (writer) {
                if (auto fn = writer->add(worker.current_time()); !fn.empty()) {
                    worker.save_vtk(fn);
                }
            }
        };
    };

    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000}) {
        // =========== EXPLICIT worker
        if (false) {
            // UPWIND
            std::cout << std::endl << "--- EXPLICIT + UPWIND --- " << std::endl;

            TestTransport1WorkerExplicit<Limiter::UPWIND> worker(n_cells, tau);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;
            if (n_cells == 20)
                CHECK(norm == Approx(0.193719381).margin(1e-5));
        }

        if (false) {
            // MINMOD
            std::cout << std::endl << "--- EXPLICIT + MINMOD --- " << std::endl;

            TestTransport1WorkerExplicit<Limiter::MINMOD> worker(n_cells, tau);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.1172775615).margin(1e-5));
        }

        // =========== THETA worker
        if (false) {
            // EXPLICIT + UPWIND
            std::cout << std::endl << "--- EXPLICIT + UPWIND --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::UPWIND> worker(n_cells, tau, 0.0);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.193719381).margin(1e-5));
        }

        if (false) {
            // EXPLICIT + MINMOD
            std::cout << std::endl << "--- EXPLICIT + MINMOD --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::MINMOD> worker(n_cells, tau, 0.0);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.1172775615).margin(1e-5));
        }

        if (true) {
            // EXPLICIT + SUPERBEE
            std::cout << std::endl << "--- EXPLICIT + SUPERBEE --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::SUPERBEE> worker(n_cells, tau, 0.0);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;
        }

        if (false) {
            // IMPLICIT + UPWIND
            std::cout << std::endl << "--- IMPLICIT + UPWIND --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::UPWIND> worker(n_cells, tau, 1.0);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.2235033611).margin(1e-5));
        }

        if (false) {
            // CRANK-NICOLSON + UPWIND
            std::cout << std::endl << "--- CRANK-NICOLSON + UPWIND --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::UPWIND> worker(n_cells, tau, 0.5);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.2101423661).margin(1e-5));
        }

        if (false) {
            // CRANK-NICOLSON + MINMOD
            std::cout << std::endl << "--- CRANK-NICOLSON + MINMOD --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::MINMOD> worker(n_cells, tau, 0.5);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.1499667987).margin(1e-5));
        }

        if (false) {
            // CRANK-NICOLSON + CENTRAL
            std::cout << std::endl << "--- CRANK-NICOLSON + CENTRAL --- " << std::endl;

            TestTransport1WorkerTheta<Limiter::CENTRAL> worker(n_cells, tau, 0.5);
            compute(worker, "");
            double norm = worker.compute_norm2();
            std::cout << n_cells << " " << norm << std::endl;

            if (n_cells == 20)
                CHECK(norm == Approx(0.1488337425).margin(1e-5));
        }
    }
}

TEST_CASE("Transport 1D solver, time measurement", "[transport1-fdm-time-measurement]") {
    const double tend = 0.5;
    const double tau = 1e-4;

    auto compute = [&](ATestTransport1Worker& worker) {
        while (worker.current_time() < tend - 1e-6) {
            // solve problem
            worker.step();
        };
    };

    // EXPLICIT + UPWIND
    cfd::dbg::Tic("EXPLICIT/UPWIND");
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000}) {
        if (true) {
            TestTransport1WorkerExplicit<Limiter::UPWIND> worker(n_cells, tau);
            compute(worker);
        }
    }
    cfd::dbg::FinReport("EXPLICIT/UPWIND");

    // EXPLICIT + UPWIND
    cfd::dbg::Tic("EXPLICIT/UPWIND_Theta");
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000}) {
        if (true) {
            TestTransport1WorkerTheta<Limiter::UPWIND> worker(n_cells, tau, 0.0);
            compute(worker);
        }
    }
    cfd::dbg::FinReport("EXPLICIT/UPWIND_Theta");

    // IMPLICIT + UPWIND
    cfd::dbg::Tic("IMPLICIT/UPWIND");
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000}) {
        if (true) {
            TestTransport1WorkerTheta<Limiter::UPWIND> worker(n_cells, tau, 1.0);
            compute(worker);
        }
    }
    cfd::dbg::FinReport("IMPLICIT/UPWIND");

    // CRANK-NICOLSON + CENTRAL
    cfd::dbg::Tic("CRANK-NICOLSON/CENTRAL");
    for (size_t n_cells: {10, 20, 50, 100, 200, 500, 1000, 2000}) {
        if (true) {
            TestTransport1WorkerTheta<Limiter::CENTRAL> worker(n_cells, tau, 0.5);
            compute(worker);
        }
    }
    cfd::dbg::FinReport("CRANK-NICOLSON/CENTRAL");
}
