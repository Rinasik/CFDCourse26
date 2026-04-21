#include "cfd/debug/printer.hpp"
#include "cfd/debug/saver.hpp"
#include "cfd/debug/tictoc.hpp"
#include "cfd/fvm/fvm_dfdn.hpp"
#include "cfd/fvm/fvm_extended_collocations.hpp"
#include "cfd/fvm/fvm_gradient.hpp"
#include "cfd/grid/regular_grid2d.hpp"
#include "cfd/grid/unstructured_grid2d.hpp"
#include "cfd/grid/vtk.hpp"
#include "cfd/mat/lodmat.hpp"
#include "cfd/mat/sparse_matrix_solver.hpp"
#include "cfd26_test.hpp"
#include "utils/filesystem.hpp"
#include "utils/vecmat.hpp"
#include <list>

using namespace cfd;

namespace {

double MC(double r) {
    return std::max(0.0, std::min(std::min(2.0 * r, (1 + r) / 2.0), 2.0));
}

double tvd_upwind_weight(const double* u, const std::vector<Vector>& grad_u, Vector cij, size_t i, size_t j) {
    // treat boundary: take boundary value
    size_t n_cells = grad_u.size();
    if (i >= n_cells) {
        return 1.0;
    } else if (j >= n_cells) {
        return 0.0;
    }

    // internals
    double dudc = dot_product(grad_u[i], cij);
    double up = u[j] - 2 * dudc;
    double denum = u[i] - u[j];
    if (std::abs(denum) < 1e-12)
        denum = 1e-12;
    double r = (u[i] - up) / denum;
    double phi = MC(r);
    return 1 - phi / 2;
}

struct CavityFvmCoupledWorker {
    CavityFvmCoupledWorker(const IGrid& grid, double Re, double tau);
    void initialize_saver(std::string stem);
    std::tuple<double, double, double> step();
    [[maybe_unused]]
    void save_current_fields(size_t iter);

    size_t vec_size() const {
        return collocations_.size();
    }

private:
    const IGrid& grid_;
    const double Re_;
    const double delta_t_;
    const FvmExtendedCollocations collocations_;
    const FvmFacesDn dfdn_computer_;
    const GaussLinearFvmCellGradient grad_computer_;

    struct BoundaryInfo {
        std::vector<size_t> bnd_colloc;
        std::vector<size_t> bnd_colloc_u0;
        std::vector<size_t> bnd_colloc_u1;
    };
    BoundaryInfo boundary_info_;

    std::vector<double> un_face_;
    std::vector<Vector> grad_p_;
    std::vector<double> du_, dv_, dn_face_;

    CsrMatrix mat_;
    std::vector<double> rhs_;
    std::vector<double> uvp_;

    double* u_;
    double* v_;
    double* p_;
    AmgcMatrixSolver slv_;

    std::shared_ptr<VtkUtils::TimeSeriesWriter> writer_;

    void to_next_iteration();
    void gather_boundary_collocations();
    std::vector<double> compute_un_rhie_chow() const;
    void compute_d(const CsrMatrix& Bu, const CsrMatrix& Bv);
    void u_equation(std::vector<double>&) const;
    void v_equation(std::vector<double>&) const;
    void continuity_equation(std::vector<double>&) const;
    void assemble_slae();
    void prepare_matrix(double* velocity, std::vector<Vector>& grad_velocity, std::vector<double>& rhs) const;

    double get_dpdn(size_t ci, size_t cj, Vector normal) const;
};

CavityFvmCoupledWorker::CavityFvmCoupledWorker(const IGrid& grid, double Re, double tau)
    : grid_(grid),
      Re_(Re),
      delta_t_(tau),
      collocations_(grid),
      dfdn_computer_(grid, collocations_),
      grad_computer_(grid, collocations_),
      slv_({
          {"solver.maxiter", "1000"},
          {"solver.type", "fgmres"},
          {"precond.coarsening.type", "smoothed_aggregation"},
          {"precond.relax.type", "ilu0"},
      }) {
    gather_boundary_collocations();

    uvp_ = std::vector<double>(3 * vec_size(), 0);
    rhs_ = std::vector<double>(3 * vec_size(), 0);
    u_ = uvp_.data();
    v_ = uvp_.data() + vec_size();
    p_ = uvp_.data() + 2 * vec_size();
    un_face_ = std::vector<double>(grid_.n_faces(), 0);
    grad_p_ = std::vector<Vector>(grid_.n_cells(), {0, 0, 0});
    du_ = std::vector<double>(vec_size(), 0);
    dv_ = std::vector<double>(vec_size(), 0);
    dn_face_ = std::vector<double>(grid_.n_faces(), 0);

    LodMatrix A(collocations_.size());
    LodMatrix B1(collocations_.size());
    LodMatrix B2(collocations_.size());
    LodMatrix C0(vec_size()), C1(vec_size()), C2(vec_size());

    for (size_t icell = 0; icell < grid_.n_cells(); ++icell) {
        double v = grid_.cell_volume(icell) / delta_t_;
        // nonstat
        A.add_value(icell, icell, v);
    }

    // - 1.0/Re * Laplace(u)
    for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
        double area = grid_.face_area(iface);

        size_t negative_colloc = collocations_.tab_face_colloc(iface)[0];
        size_t positive_colloc = collocations_.tab_face_colloc(iface)[1];
        for (const std::pair<const size_t, double>& iter: dfdn_computer_.linear_combination(iface)) {
            size_t column = iter.first;
            double coef = -1.0 / Re_ * area * iter.second;
            A.add_value(negative_colloc, column, coef);
            A.add_value(positive_colloc, column, -coef);
        }

        {
            // delta_t_ * area * ny / 2
            double value_x = area * grid_.face_normal(iface).x * 0.5;
            double value_y = area * grid_.face_normal(iface).y * 0.5;

            if (collocations_.is_boundary_colloc(negative_colloc)) {
                B2.add_value(positive_colloc, negative_colloc, -2 * value_x);
                B1.add_value(positive_colloc, negative_colloc, -2 * value_y);

            } else if (collocations_.is_boundary_colloc(positive_colloc)) {
                B2.add_value(negative_colloc, positive_colloc, 2 * value_x);
                B1.add_value(negative_colloc, positive_colloc, 2 * value_y);
            } else {
                B2.add_value(negative_colloc, negative_colloc, value_x);
                B2.add_value(negative_colloc, positive_colloc, value_x);
                B2.add_value(positive_colloc, negative_colloc, -value_x);
                B2.add_value(positive_colloc, positive_colloc, -value_x);

                B1.add_value(negative_colloc, negative_colloc, value_y);
                B1.add_value(negative_colloc, positive_colloc, value_y);
                B1.add_value(positive_colloc, negative_colloc, -value_y);
                B1.add_value(positive_colloc, positive_colloc, -value_y);
            }
        }
    }

    for (size_t icolloc: boundary_info_.bnd_colloc) {
        A.set_unit_row(icolloc);
        B1.remove_row(icolloc);
        B2.remove_row(icolloc);
    }

    CsrMatrix Bu = assemble_block_matrix(vec_size(), vec_size(), {{&A, nullptr, &B2}});
    CsrMatrix Bv = assemble_block_matrix(vec_size(), vec_size(), {{nullptr, &A, &B1}});
    compute_d(Bu, Bv);

    CsrMatrix Bcontinuity;

    {
        for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
            size_t negative_colloc = collocations_.tab_face_colloc(iface)[0];
            size_t positive_colloc = collocations_.tab_face_colloc(iface)[1];
            double area = grid_.face_area(iface);
            Vector normal = grid_.face_normal(iface);
            double nx = normal.x;
            double ny = normal.y;

            // (u_i + u_j)/2
            {
                double value_x = 0.5 * area * nx;
                double value_y = 0.5 * area * ny;

                if (collocations_.is_boundary_colloc(negative_colloc)) {
                    C0.add_value(positive_colloc, negative_colloc, -2 * value_x);
                    C1.add_value(positive_colloc, negative_colloc, -2 * value_y);
                } else if (collocations_.is_boundary_colloc(positive_colloc)) {
                    C0.add_value(negative_colloc, positive_colloc, 2 * value_x);
                    C1.add_value(negative_colloc, positive_colloc, 2 * value_y);
                } else {
                    C0.add_value(negative_colloc, negative_colloc, value_x);
                    C0.add_value(negative_colloc, positive_colloc, value_x);
                    C0.add_value(positive_colloc, negative_colloc, -value_x);
                    C0.add_value(positive_colloc, positive_colloc, -value_x);

                    C1.add_value(negative_colloc, negative_colloc, value_y);
                    C1.add_value(negative_colloc, positive_colloc, value_y);
                    C1.add_value(positive_colloc, negative_colloc, -value_y);
                    C1.add_value(positive_colloc, positive_colloc, -value_y);
                }
            }

            if (collocations_.is_internal_colloc(negative_colloc) &&
                collocations_.is_internal_colloc(positive_colloc)) {
                // dij * (dp/dn)_ij
                for (const std::pair<const size_t, double>& iter: dfdn_computer_.linear_combination(iface)) {
                    size_t column = iter.first;
                    double coef = -dn_face_[iface] * area * iter.second;
                    C2.add_value(negative_colloc, column, coef);
                    C2.add_value(positive_colloc, column, -coef);
                }
            }
        }

        // boundary condition: dp/dn = 0
        for (size_t icolloc: boundary_info_.bnd_colloc) {
            C0.remove_row(icolloc);
            C1.remove_row(icolloc);
            C2.remove_row(icolloc);
            size_t iface = collocations_.face_index(icolloc);
            double area = grid_.face_area(iface);
            double sgn = (collocations_.tab_face_colloc(iface)[1] == icolloc) ? 1.0 : -1.0;

            for (const std::pair<const size_t, double>& iter: dfdn_computer_.linear_combination(iface)) {
                size_t column = iter.first;
                double coef = sgn * area * iter.second;
                C2.add_value(icolloc, column, coef);
            }
        };

        C0.remove_row(0);
        C1.remove_row(0);
        C2.set_unit_row(0);
        Bcontinuity = assemble_block_matrix(vec_size(), vec_size(), {{&C0, &C1, &C2}});
    }

    mat_ = assemble_block_matrix(vec_size(), 3 * vec_size(), {{&Bu}, {&Bv}, {&Bcontinuity}});
    slv_.set_matrix(mat_);

    to_next_iteration();
}

void CavityFvmCoupledWorker::gather_boundary_collocations() {
    BoundaryInfo& bi = boundary_info_;

    std::list<std::pair<size_t, size_t>> colloc_faces;
    for (size_t icolloc: collocations_.face_collocations) {
        size_t iface = collocations_.face_index(icolloc);
        bi.bnd_colloc.push_back(icolloc);
        if (std::abs(grid_.face_center(iface).y - 1) < 1e-6) {
            bi.bnd_colloc_u1.push_back(icolloc);
        } else {
            bi.bnd_colloc_u0.push_back(icolloc);
        }
    }
}

void CavityFvmCoupledWorker::initialize_saver(std::string stem) {
    writer_.reset(new VtkUtils::TimeSeriesWriter(stem));
};

void CavityFvmCoupledWorker::to_next_iteration() {
    assemble_slae();
};

void CavityFvmCoupledWorker::compute_d([[maybe_unused]] const CsrMatrix& Bu, [[maybe_unused]] const CsrMatrix& Bv) {
    // du, dv
    for (size_t i = 0; i < grid_.n_cells(); ++i) {
        double vol = grid_.cell_volume(i);
        du_[i] = vol / Bu.value(i, i);
        dv_[i] = vol / Bv.value(i, vec_size() + i);
    }

    // dn_face
    for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
        auto [ci, cj] = collocations_.tab_face_colloc(iface);
        Vector normal = grid_.face_normal(iface);
        Vector d_face;
        if (collocations_.is_boundary_colloc(ci)) {
            d_face = Vector{du_[cj], dv_[cj]};
        } else if (collocations_.is_boundary_colloc(cj)) {
            d_face = Vector{du_[ci], dv_[ci]};
        } else {
            d_face = Vector{0.5 * (du_[ci] + du_[cj]), 0.5 * (dv_[ci] + dv_[cj])};
        }
        // d is a tensor tensor(x,0; 0, y) => d_nn = d_xx * nx^2 + d_yy * ny^2, d_ns = 0 assuming d_xx = d_yy
        dn_face_[iface] = d_face.x * normal.x * normal.x + d_face.y * normal.y * normal.y;
    }
    du_.back() = 0;
}

void CavityFvmCoupledWorker::u_equation(std::vector<double>& rhs) const {
    std::fill(rhs.begin(), rhs.end(), 0.0);
    std::vector<Vector> grad_u = grad_computer_.compute(u_);

    prepare_matrix(u_, grad_u, rhs);

    // boundary conditions
    for (size_t icolloc: boundary_info_.bnd_colloc) {
        rhs[icolloc] = 0;
    }
    for (size_t icolloc: boundary_info_.bnd_colloc_u1) {
        rhs[icolloc] = 1;
    }
};

void CavityFvmCoupledWorker::v_equation(std::vector<double>& rhs) const {
    std::fill(rhs.begin(), rhs.end(), 0.0);
    std::vector<Vector> grad_v = grad_computer_.compute(v_);

    prepare_matrix(v_, grad_v, rhs);

    // boundary conditions
    for (size_t icolloc: boundary_info_.bnd_colloc) {
        rhs[icolloc] = 0;
    }
};

void CavityFvmCoupledWorker::prepare_matrix(double* velocity, std::vector<Vector>& grad_velocity,
                                            std::vector<double>& rhs) const {
    // cell loop
    for (size_t icell = 0; icell < grid_.n_cells(); ++icell) {
        double v = grid_.cell_volume(icell) / delta_t_;
        // nonstat
        rhs[icell] += v * velocity[icell];
    }
    // face loop
    for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
        size_t negative_colloc = collocations_.tab_face_colloc(iface)[0];
        size_t positive_colloc = collocations_.tab_face_colloc(iface)[1];
        double area = grid_.face_area(iface);
        double un = un_face_[iface];

        // + convection
        {
            size_t i = negative_colloc; // upwind cell
            size_t j = positive_colloc; // downwind cell
            double coef = area * un;

            if (un < 0) {
                std::swap(i, j);
                coef *= -1;
            };
            Vector cij = collocations_.points[j] - collocations_.points[i];
            double wi = tvd_upwind_weight(velocity, grad_velocity, cij, i, j);
            double wj = 1 - wi;

            double flux = coef * (velocity[i] * wi + velocity[j] * wj);
            rhs[i] -= flux;
            rhs[j] += flux;
        }
    }
}

double CavityFvmCoupledWorker::get_dpdn(size_t ci, size_t cj, Vector normal) const {
    double d_dpdn_i = dot_product(Vector{grad_p_[ci].x * du_[ci], grad_p_[ci].y * dv_[ci]}, normal);
    double d_dpdn_j = dot_product(Vector{grad_p_[cj].x * du_[cj], grad_p_[cj].y * dv_[cj]}, normal);

    double dpdn = 0.5 * (d_dpdn_i + d_dpdn_j);

    return dpdn;
}

std::vector<double> CavityFvmCoupledWorker::compute_un_rhie_chow() const {

    std::vector<double> ret(grid_.n_faces());
    std::vector<double> dpdn_face = dfdn_computer_.compute(p_);

    for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
        size_t ci = grid_.tab_face_cell(iface)[0];
        size_t cj = grid_.tab_face_cell(iface)[1];
        if (ci == INVALID_INDEX || cj == INVALID_INDEX) {
            // bc: un = 0 at each boundary
            ret[iface] = 0;
        } else {
            // Rhie-Chow interpolation
            Vector normal = grid_.face_normal(iface);
            Vector uvec_i = Vector(u_[ci], v_[ci]);
            Vector uvec_j = Vector(u_[cj], v_[cj]);

            double u_i = dot_product(uvec_i, normal);
            double u_j = dot_product(uvec_j, normal);

            double d_dpdn_ij = dn_face_[iface] * dpdn_face[iface];
            double dpdn = get_dpdn(ci, cj, normal);

            ret[iface] = 0.5 * (u_i + u_j) + dpdn - d_dpdn_ij;
        }
    }

    return ret;
}

void CavityFvmCoupledWorker::continuity_equation(std::vector<double>& rhs) const {
    std::fill(rhs.begin(), rhs.end(), 0.0);

    // face loop
    for (size_t iface = 0; iface < grid_.n_faces(); ++iface) {
        size_t negative_colloc = collocations_.tab_face_colloc(iface)[0];
        size_t positive_colloc = collocations_.tab_face_colloc(iface)[1];
        double area = grid_.face_area(iface);
        Vector normal = grid_.face_normal(iface);

        if (collocations_.is_internal_colloc(negative_colloc) && collocations_.is_internal_colloc(positive_colloc)) {

            // 0.5 * ( d_i * (dp/dn)_i + d_j * (dp/dn)_ j)
            double dpdn = get_dpdn(negative_colloc, positive_colloc, normal);

            rhs[negative_colloc] += -area * dpdn;
            rhs[positive_colloc] += area * dpdn;
        }
    }

    for (size_t icolloc: boundary_info_.bnd_colloc) {
        rhs[icolloc] = 0;
    };
    // p=0 at icell=0

    rhs[0] = 0;
};

void CavityFvmCoupledWorker::assemble_slae() {
    std::vector<double> rhs_u(vec_size(), 0);
    std::vector<double> rhs_v(vec_size(), 0);
    std::vector<double> rhs_continuity(vec_size(), 0);

    u_equation(rhs_u);
    v_equation(rhs_v);
    continuity_equation(rhs_continuity);

    std::copy(rhs_u.begin(), rhs_u.end(), rhs_.begin());
    std::copy(rhs_v.begin(), rhs_v.end(), rhs_.begin() + vec_size());
    std::copy(rhs_continuity.begin(), rhs_continuity.end(), rhs_.begin() + 2 * vec_size());
}

std::tuple<double, double, double> CavityFvmCoupledWorker::step() {
    std::vector<double> uvp_old(uvp_);
    slv_.solve(rhs_, uvp_);

    // d/dt
    double dudt = 0, dvdt = 0, dpdt = 0;
    for (size_t i = 0; i < vec_size(); ++i) {
        dudt = std::max(dudt, std::abs(uvp_old[i] - uvp_[i]));
        dvdt = std::max(dvdt, std::abs(uvp_old[i + vec_size()] - uvp_[i + vec_size()]));
        dpdt = std::max(dvdt, std::abs(uvp_old[i + 2 * vec_size()] - uvp_[i + 2 * vec_size()]));
    }
    dudt /= delta_t_;
    dvdt /= delta_t_;
    dpdt /= delta_t_;

    // additional values
    grad_p_ = grad_computer_.compute(p_);
    un_face_ = compute_un_rhie_chow();

    to_next_iteration();
    return std::tuple<double, double, double>(dudt, dvdt, dpdt);
}

void CavityFvmCoupledWorker::save_current_fields(size_t iter) {
    if (writer_) {
        std::string filepath = writer_->add_iter(iter);
        grid_.save_vtk(filepath);
        const size_t nc = grid_.n_cells();
        VtkUtils::add_cell_data(std::vector<double>(p_, p_ + nc), "pressure", filepath, grid_.n_cells());
        VtkUtils::add_cell_vector(std::vector<double>(u_, u_ + nc), std::vector<double>(v_, v_ + nc), "velocity",
                                  filepath, grid_.n_cells());
    }
}

} // namespace

TEST_CASE("Cavity FVM-SIMPLE coupled algorithm", "[cavity-fvm-coupled]") {
    std::cout << std::endl << "--- cfd26_test [cavity-fvm-coupled] --- " << std::endl;

    // problem parameters
    double Re = 100;
    size_t max_it = 10'000;
    double eps = 1e-4;

    // worker initialization

    // iterations loop
    double dpdt, dudt, dvdt;
    for (int n_cells: {30}) {
        // std::string fn = test_directory_file("pebigrid_" + std::to_string(n_cells * n_cells) + ".vtk");
        // UnstructuredGrid2D grid = UnstructuredGrid2D::vtk_read(fn);
        RegularGrid2D grid(0, 1, 0, 1, n_cells, n_cells);
        for (double tau: {0.2}) {
            CavityFvmCoupledWorker worker(grid, Re, tau);
            worker.initialize_saver("cavity-fvm-coupled");

            size_t it = 0;
            double nrm;
            dbg::Tic("proccess");
            for (it = 1; it < max_it; ++it) {
                auto tuple = worker.step();

                dudt = std::get<0>(tuple);
                dvdt = std::get<1>(tuple);
                dpdt = std::get<2>(tuple);

                nrm = std::max(std::max(dudt, dvdt), dpdt);
                // print norm and friction force
                // std::cout << it << " " << nrm << std::endl;

                // std::cout << dudt << " " << dvdt << " " << dpdt << std::endl;
                // export solution to vtk
                // worker.save_current_fields(it);

                // break if residual is low enough
                if (nrm < eps) {
                    break;
                }
            }
            dbg::FinReport("proccess");

            CHECK(it == 65);
            CHECK(std::fabs(nrm - 9.22495e-05) < 1e-6);
        }
    }
}
