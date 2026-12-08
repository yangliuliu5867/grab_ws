#include "grab_minco_cpp.h"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kSegments = 4;
constexpr int kChannels = 5;
constexpr int kParams = 19;
constexpr int kFields = kChannels * (1 + kParams);
constexpr int kHullControls = 40;
constexpr double kActiveRowTolerance = 1.e-12;  // Matches the Python minimum-row reduction.

using Gradient = Eigen::Matrix<double, 1, kParams>;
using Vectors = Eigen::Matrix<double, Eigen::Dynamic, kFields, Eigen::RowMajor>;
using Coefficients = Eigen::Matrix<double, 6, kFields, Eigen::RowMajor>;
using Basis = Eigen::Matrix<double, Eigen::Dynamic, 6, Eigen::RowMajor>;
using Matrix6 = Eigen::Matrix<double, 6, 6, Eigen::RowMajor>;
using Row6 = Eigen::Matrix<double, 1, 6>;

struct Dual {
    double value;
    Gradient gradient;

    Dual(double v = 0.) : value(v), gradient(Gradient::Zero()) {}
    Dual(double v, const Gradient& g) : value(v), gradient(g) {}
};

Dual operator+(const Dual& a, const Dual& b) { return {a.value + b.value, a.gradient + b.gradient}; }
Dual operator-(const Dual& a, const Dual& b) { return {a.value - b.value, a.gradient - b.gradient}; }
Dual operator-(const Dual& a) { return {-a.value, -a.gradient}; }
Dual operator*(const Dual& a, const Dual& b) {
    return {a.value*b.value, a.gradient*b.value + a.value*b.gradient};
}
Dual operator*(const Dual& a, double b) { return {a.value*b, a.gradient*b}; }
Dual operator*(double a, const Dual& b) { return b*a; }
Dual operator/(const Dual& a, const Dual& b) {
    const double value = a.value/b.value;
    return {value, (a.gradient-value*b.gradient)/b.value};
}
Dual absolute(const Dual& x) {
    return x.value == 0. ? Dual{} : x.value < 0. ? -x : x;
}
Dual positive(const Dual& x) { return x.value > 0. ? x : Dual{}; }

using Vec = std::array<Dual, 3>;
using Rotation = std::array<Vec, 3>;  // columns

Vec constant(const double* values) { return {values[0], values[1], values[2]}; }
Vec operator+(const Vec& a, const Vec& b) { return {a[0]+b[0], a[1]+b[1], a[2]+b[2]}; }
Vec operator-(const Vec& a, const Vec& b) { return {a[0]-b[0], a[1]-b[1], a[2]-b[2]}; }
Vec operator*(const Vec& a, const Dual& b) { return {a[0]*b, a[1]*b, a[2]*b}; }
Vec operator*(const Vec& a, double b) { return {a[0]*b, a[1]*b, a[2]*b}; }
Vec operator/(const Vec& a, const Dual& b) { return {a[0]/b, a[1]/b, a[2]/b}; }

Dual dot(const Vec& a, const Vec& b) {
    return {a[0].value*b[0].value + a[1].value*b[1].value + a[2].value*b[2].value,
            (a[0].gradient*b[0].value + a[1].gradient*b[1].value + a[2].gradient*b[2].value)
            + (a[0].value*b[0].gradient + a[1].value*b[1].gradient + a[2].value*b[2].gradient)};
}

Dual dot_fixed(const Vec& a, const double* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

Vec cross(const Vec& a, const Vec& b) {
    Vec result;
    for (int i = 0; i < 3; ++i) {
        const int j = (i+1)%3, k = (i+2)%3;
        result[i] = {a[j].value*b[k].value - a[k].value*b[j].value,
                     a[j].gradient*b[k].value + a[j].value*b[k].gradient
                     - a[k].gradient*b[j].value - a[k].value*b[j].gradient};
    }
    return result;
}

Dual norm(const Vec& x, double squared_epsilon = 0., double derivative_floor = 0.) {
    const double value = std::sqrt(x[0].value*x[0].value + x[1].value*x[1].value
                                 + x[2].value*x[2].value + squared_epsilon);
    const double divisor = std::max(value, derivative_floor);
    return {value, (x[0].value/divisor)*x[0].gradient + (x[1].value/divisor)*x[1].gradient
                  + (x[2].value/divisor)*x[2].gradient};
}

Vec unit_rate(const Vec& unit, const Dual& length, const Vec& rate) {
    return (rate-unit*dot(unit, rate))/length;
}
Vec rotate(const Rotation& r, const Vec& point) {
    return {dot({r[0][0], r[1][0], r[2][0]}, point),
            dot({r[0][1], r[1][1], r[2][1]}, point),
            dot({r[0][2], r[1][2], r[2][2]}, point)};
}

struct Grid {
    std::vector<double> u, weights;
    Basis basis;
    std::array<Vectors, kSegments> samples;
    bool valid = false;

    Grid(int n, const double* nodes, const double* w, const double* b)
        : u(nodes, nodes+n), weights(w, w+n),
          basis(Eigen::Map<const Basis>(b, 4*n, 6)) {
        for (auto& sample : samples) sample.resize(4*n, kFields);
    }

    int count() const { return static_cast<int>(u.size()); }
};

struct Group {
    int offset = 0;
};

struct PhysicalLayout {
    int rows = 0;
    std::vector<int> group_widths;
    std::array<Group, 4> height, low_thrust, high_thrust, yaw_upper, yaw_lower, corridor;
    std::array<Group, 2> speed, gap;
    std::array<Group, 3> firm;
    std::vector<std::array<Group, 4>> obstacles;

    template<std::size_t N>
    void assign(std::array<Group, N>& block, int width) {
        for (Group& group : block) {
            group = {rows};
            group_widths.push_back(width);
            rows += width;
        }
    }

    explicit PhysicalLayout(const GrabProblemParameters& p) : obstacles(p.obstacles) {
        const int n = p.hard_samples;
        assign(height, 2*n);
        assign(low_thrust, n);
        assign(high_thrust, n);
        assign(speed, kHullControls);
        assign(gap, n);
        assign(firm, 1);
        if (p.planes_per_segment) assign(corridor, n*p.planes_per_segment);
        for (auto& obstacle : obstacles) assign(obstacle, n);
        assign(yaw_upper, kHullControls);
        assign(yaw_lower, kHullControls);
    }
};

void write_row(int index, const Dual& row, double* values, double* jacobian) {
    values[index] = row.value;
    Eigen::Map<Gradient>(jacobian + index*kParams) = row.gradient;
}

struct PhysicalWriter {
    double* values;
    double* jacobian;

    void put(Group group, int within, const Dual& row) const {
        write_row(group.offset+within, row, values, jacobian);
    }
};

enum ReportEntry {
    yaw_rate, coupled_clearance, table_clearance, approach_gap, entry_corridor,
    contact_position, entry_gap_at_contact, capture_axial, capture_gap, clamp_lateral,
    contact_closing_speed, clamp_height, clamp_vertical_speed, firm_gap, clamp_duration,
    contact_speed, contact_tilt, minimum_thrust, maximum_thrust, winch_travel, winch_speed,
    approach_pitch, approach_speed, retreat_reverse_speed, report_count
};

struct Objective {
    Dual total;
    double* report;

    explicit Objective(double* output, bool has_safety, bool alignment) : report(output) {
        if (!report) return;
        std::fill_n(report, report_count, 0.);
        const double absent = std::numeric_limits<double>::quiet_NaN();
        if (!has_safety) report[coupled_clearance] = absent;
        if (!alignment) report[clamp_lateral] = report[contact_closing_speed] = absent;
    }

    void penalize(ReportEntry entry, const Dual& margin, double weight,
                  double quadrature = 1., int segment = -1) {
        if (report) report[entry] = std::max(report[entry], margin.value);
        if (!(margin.value > 0.)) return;
        const double weighted_square = weight*quadrature*margin.value*margin.value;
        const double cost = weighted_square*margin.value;
        total.value += cost;
        total.gradient += (3.*weighted_square)*margin.gradient;
        if (segment >= 0) total.gradient[12+segment] += cost;
    }
};

struct Frame {
    Rotation rotation;
    Vec heading_side;
    Dual thrust, lateral_length;
};

struct Sample {
    Vec position, velocity;
    Dual travel, travel_rate, heading_rate, gap;
    std::array<Vec, 2> tips;
    std::array<Dual, 2> heights;
    Frame frame;
};

std::vector<double> copy_data(const double* p, std::size_t size) {
    return size ? std::vector<double>(p, p+size) : std::vector<double>();
}

class Problem {
public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW
    const GrabProblemParameters p;
    const PhysicalLayout layout;

    explicit Problem(const GrabProblemConfig& config)
        : p(config.parameters), layout(p),
          regular(p.samples, config.u, config.weights, config.basis),
          hard(p.hard_samples, config.hard_u, config.hard_weights, config.hard_basis),
          hermite(Eigen::Map<const Matrix6>(config.hermite)),
          jerk_gram(Eigen::Map<const Matrix6>(config.jerk_gram)),
          jerk_basis(Eigen::Map<const Basis>(config.jerk_basis, 3, 6)),
          hull(Eigen::Map<const Basis>(config.velocity_hull, kHullControls, 6)),
          planes(copy_data(config.planes, 4*p.planes_per_segment*4)),
          obstacles(copy_data(config.obstacle_vertices, 24*p.obstacles)),
          kinematics(copy_data(config.kinematics, 6*p.kinematics_count)),
          kinematics_first(copy_data(config.kinematics_first, 6*std::max(1, p.kinematics_count-1))),
          kinematics_second(copy_data(config.kinematics_second, 6*std::max(1, p.kinematics_count-2))),
          full_values(layout.rows), full_jacobian(layout.rows*kParams) {
        std::copy_n(config.jerk_weights, 3, jerk_weights.begin());
        for (int i = 0; i < 8; ++i) collision_vertices[i] = constant(config.collision_vertices+3*i);
        if (p.obstacles) {
            for (int i = 0; i < 3; ++i) {
                obstacle_axes[i] = {config.obstacle_axes[i], config.obstacle_axes[3+i], config.obstacle_axes[6+i]};
            }
        }
    }

    void evaluate(const double* params, int mode, double* values, double* jacobian, double* report);
    void winch(const double* params, bool condition_start, double* values, double* jacobian);
    void trajectory(const double* params, double* times, double* c, double* jacobian);

private:
    Grid regular, hard;
    Matrix6 hermite, jerk_gram;
    Basis jerk_basis, hull;
    std::vector<double> planes, obstacles, kinematics, kinematics_first, kinematics_second;
    std::vector<double> full_values, full_jacobian;
    std::array<double, 3> jerk_weights;
    std::array<Vec, 8> collision_vertices;
    std::array<Vec, 3> obstacle_axes;
    std::array<double, kParams> current{};
    bool valid = false;
    std::array<double, kSegments> duration{};
    std::array<std::array<double, 4>, kSegments> inverse_time{};
    std::array<Coefficients, kSegments> coefficients;

    void build_trajectory(const double* params);
    template<int Channels, std::size_t Free>
    void eliminate(const double* params, int first_channel, const std::array<int, Free>& free,
                   const std::array<Matrix6, 4>& span, const std::array<Matrix6, 4>& time_gram,
                   const Eigen::Matrix<double, 15, 15>& system);

    void prepare(Grid& grid);
    Dual sample_field(const Grid& grid, int segment, int node, int order, int channel) const;
    Vec sample_vector(const Grid& grid, int segment, int node, int order) const;
    Dual evaluate_basis(const Row6& basis, int segment, int order, int channel) const;
    Sample sample(const Grid& grid, int segment, int node) const;
    Vec tip_slope(const Dual& travel, int rod) const;
    double polynomial(const std::vector<double>& coeff, int index, double normalized) const;
    void safety(const Sample& state, int segment, int node,
                const PhysicalWriter* writer, Objective* objective) const;
    void physical(double* values, double* jacobian, bool condensed);
    void objective(Grid& grid, double* values, double* jacobian, double* report);
};

constexpr int knot_power(int index) { return index%3; }

template<int Channels, std::size_t Free>
void Problem::eliminate(const double* params, int first_channel, const std::array<int, Free>& free,
                        const std::array<Matrix6, 4>& span, const std::array<Matrix6, 4>& time_gram,
                        const Eigen::Matrix<double, 15, 15>& system) {
    constexpr int F = static_cast<int>(Free);
    constexpr int directions = Channels*kParams;
    Eigen::Matrix<double, F, F> reduced;
    Eigen::Matrix<double, F, 15> rows;
    Eigen::Matrix<double, 15, Channels> states = Eigen::Matrix<double, 15, Channels>::Zero();
    Eigen::Matrix<double, 15, directions, Eigen::RowMajor> derivative =
        Eigen::Matrix<double, 15, directions, Eigen::RowMajor>::Zero();

    for (int i = 0; i < F; ++i) {
        rows.row(i) = system.row(free[i]);
        for (int j = 0; j < F; ++j) reduced(i,j) = system(free[i],free[j]);
    }
    Eigen::LLT<Eigen::Matrix<double, F, F>, Eigen::Upper> llt(reduced);
    if (llt.info() != Eigen::Success) throw std::domain_error("MINCO Cholesky failed");

    for (int channel = 0; channel < Channels; ++channel) {
        for (int order = 0; order < 3; ++order) {
            states(order, channel) = p.start[5*order+first_channel+channel];
            states(12+order, channel) = p.finish[5*order+first_channel+channel];
        }
        for (int knot = 0; knot < 3; ++knot) {
            const int parameter = first_channel == 0 ? 4*knot+channel : 16+knot;
            states(3*(knot+1), channel) = params[parameter];
            derivative(3*(knot+1), channel*kParams+parameter) = 1.;
        }
    }

    const Eigen::Matrix<double, F, Channels> solved = llt.solve(-(rows*states));
    for (int i = 0; i < F; ++i) states.row(free[i]) = solved.row(i);

    Eigen::Matrix<double, F, directions, Eigen::RowMajor> rhs = -(rows*derivative);
    for (int segment = 0; segment < 4; ++segment) {
        const Eigen::Matrix<double, 6, Channels> time_rhs =
            time_gram[segment]*states.template middleRows<6>(3*segment);
        for (int i = 0; i < F; ++i) {
            const int row = free[i]-3*segment;
            if (row < 0 || row >= 6) continue;
            for (int d = 0; d < Channels; ++d) rhs(i, d*kParams+12+segment) -= time_rhs(row,d);
        }
    }
    llt.solveInPlace(rhs);
    for (int i = 0; i < F; ++i) derivative.row(free[i]) = rhs.row(i);

    for (int segment = 0; segment < 4; ++segment) {
        const auto state = states.template middleRows<6>(3*segment);
        const Eigen::Matrix<double, 6, Channels> values = span[segment]*state;
        Eigen::Matrix<double, 6, directions, Eigen::RowMajor> sensitivities =
            span[segment]*derivative.template middleRows<6>(3*segment);
        Matrix6 span_rate = span[segment];
        for (int column = 0; column < 6; ++column) span_rate.col(column) *= knot_power(column);
        const Eigen::Matrix<double, 6, Channels> rate = span_rate*state;
        for (int d = 0; d < Channels; ++d) {
            sensitivities.col(d*kParams+12+segment) += rate.col(d);
            const int offset = (first_channel+d)*(1+kParams);
            coefficients[segment].col(offset) = values.col(d);
            coefficients[segment].template middleCols<kParams>(offset+1) =
                sensitivities.template middleCols<kParams>(d*kParams);
        }
    }
}

void Problem::build_trajectory(const double* params) {
    if (valid && std::equal(current.begin(), current.end(), params)) return;
    valid = false;
    regular.valid = hard.valid = false;

    std::array<Matrix6, 4> span, time_gram;
    Eigen::Matrix<double, 15, 15> system = Eigen::Matrix<double, 15, 15>::Zero();
    for (int segment = 0; segment < 4; ++segment) {
        const double t = std::exp(params[12+segment]);
        duration[segment] = t;
        inverse_time[segment] = {1., 1./t, 1./(t*t), 1./std::pow(t, 3)};
        std::array<double, 6> negative_powers;
        for (int exponent = 0; exponent < 6; ++exponent) {
            negative_powers[exponent] = std::pow(t, -exponent);
        }
        const double scales[] = {1., t, t*t};
        for (int row = 0; row < 6; ++row) {
            for (int col = 0; col < 6; ++col) {
                const int exponent = knot_power(row)+knot_power(col)-5;
                const double gram = jerk_gram(row,col)*negative_powers[-exponent];
                system(3*segment+row,3*segment+col) += gram;
                time_gram[segment](row,col) = exponent*gram;
                span[segment](row,col) = hermite(row,col)*scales[knot_power(col)];
            }
        }
    }
    eliminate<4>(params, 0, std::array<int, 6>{4,5,7,8,10,11}, span, time_gram, system);
    eliminate<1>(params, 4, std::array<int, 4>{4,5,10,11}, span, time_gram, system);
    std::copy_n(params, kParams, current.begin());
    valid = true;
}

void Problem::trajectory(const double* params, double* times, double* c, double* jacobian) {
    build_trajectory(params);
    std::copy(duration.begin(), duration.end(), times);
    for (const auto& segment : coefficients) {
        for (int i = 0; i < 6; ++i) {
            for (int d = 0; d < kChannels; ++d) {
                const double* cell = &segment(i,d*(1+kParams));
                *c++ = *cell;
                std::copy_n(cell+1, kParams, jacobian);
                jacobian += kParams;
            }
        }
    }
}

Row6 spline_basis(double u, int order) {
    Row6 basis = Row6::Zero();
    double power = 1.;
    for (int i = order; i < 6; ++i) {
        double multiplier = 1.;
        for (int factor = 0; factor < order; ++factor) multiplier *= i-factor;
        basis[i] = power*multiplier;
        power *= u;
    }
    return basis;
}

Dual Problem::evaluate_basis(const Row6& basis, int segment, int order, int channel) const {
    const Eigen::Matrix<double, 1, 1+kParams> fields =
        basis*coefficients[segment].template middleCols<1+kParams>(channel*(1+kParams));
    const double scale = inverse_time[segment][order];
    Dual result(fields[0]*scale, fields.tail<kParams>()*scale);
    result.gradient[12+segment] -= order*result.value;
    return result;
}

int interior_extrema(const std::array<double, 5>& polynomial, int degree, std::array<double, 6>& nodes) {
    while (degree > 0 && polynomial[degree] == 0.) --degree;
    int size = 2;
    if (degree == 1) {
        const double root = -polynomial[0]/polynomial[1];
        if (root > 0. && root < 1.) nodes[size++] = root;
    } else if (degree > 1) {
        // Leading zero roots only duplicate the endpoint. Deflate before the eigensolve.
        int first = 0;
        while (first < degree && polynomial[first] == 0.) ++first;
        const int n = degree-first;
        if (!n) return size;
        if (n == 1) {
            const double root = -polynomial[first]/polynomial[degree];
            if (root > 0. && root < 1.) nodes[size++] = root;
        } else {
            using Companion = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 4, 4>;
            Companion companion = Companion::Zero(n,n);
            for (int i = 0; i < n-1; ++i) companion(i+1,i) = 1.;
            for (int i = 0; i < n; ++i) companion(i,n-1) = -polynomial[first+i]/polynomial[degree];
            Eigen::EigenSolver<Companion> solver(companion, false);
            if (solver.info() != Eigen::Success) throw std::domain_error("Winch extrema eigensolve failed");
            const auto roots = solver.eigenvalues();
            for (int i = 0; i < n; ++i) {
                const double root = roots[i].real();
                if (std::abs(roots[i].imag()) < 1.e-9 && root > 0. && root < 1.) nodes[size++] = root;
            }
            std::sort(nodes.begin()+2, nodes.begin()+size);
        }
    }
    return size;
}

void Problem::winch(const double* params, bool condition_start, double* values, double* jacobian) {
    build_trajectory(params);
    for (int segment = 0; segment < 4; ++segment) {
        for (int order = 0; order < 2; ++order) {
            std::array<double, 5> polynomial{};
            for (int i = order+1; i < 6; ++i) {
                polynomial[i-order-1] = i*(order ? i-1 : 1)*coefficients[segment](i,3*(1+kParams));
            }
            std::array<double, 6> nodes{0., 1.};
            const int size = interior_extrema(polynomial, 4-order, nodes);
            Dual low, high;
            for (int index = 0; index < size; ++index) {
                const Dual row = (segment == 0 && index == 0) ? Dual(p.start[5*order+3])
                    : (segment == 3 && index == 1) ? Dual(p.finish[5*order+3])
                    : evaluate_basis(spline_basis(nodes[index], order), segment, order, 3);
                if (index == 0 || row.value < low.value) low = row;
                if (index == 0 || row.value > high.value) high = row;
            }
            const double limit = order ? p.v_max : p.delta_max;
            write_row(4*segment+2*order, low+(order ? limit : 0.), values, jacobian);
            write_row(4*segment+2*order+1, limit-high, values, jacobian);
        }
    }
    if (condition_start && p.start[3] == 0. && p.start[8] == 0. && p.start[13] == 0.) {
        // At the stationary open boundary delta(u) = u^3 (c3 + c4*u + c5*u^2).
        const auto q = coefficients[0].col(3*(1+kParams)).tail<3>();
        double best = q[0];
        double best_u = 0.;
        if (q.sum() < best) {
            best = q.sum();
            best_u = 1.;
        }
        if (q[2] > 0. && -2.*q[2] < q[1] && q[1] < 0.) {
            const double u = -q[1]/(2.*q[2]);
            if (q[0]+q[1]*u+q[2]*u*u < best) best_u = u;
        }
        Row6 basis;
        basis << 0., 0., 0., 1., best_u, best_u*best_u;
        write_row(0, evaluate_basis(basis, 0, 0, 3), values, jacobian);
    }
}

void Problem::prepare(Grid& grid) {
    if (grid.valid) return;
    for (int segment = 0; segment < 4; ++segment) {
        grid.samples[segment].noalias() = grid.basis*coefficients[segment];
    }
    grid.valid = true;
}

Dual Problem::sample_field(const Grid& grid, int segment, int node, int order, int channel) const {
    const auto& samples = grid.samples[segment];
    const int row = order*grid.count()+node;
    const int offset = channel*(1+kParams);
    const double scale = inverse_time[segment][order];
    Dual x(samples(row,offset)*scale, samples.template block<1,kParams>(row,offset+1)*scale);
    x.gradient[12+segment] -= order*x.value;
    return x;
}

Vec Problem::sample_vector(const Grid& grid, int segment, int node, int order) const {
    return {sample_field(grid, segment, node, order, 0), sample_field(grid, segment, node, order, 1),
            sample_field(grid, segment, node, order, 2)};
}

double Problem::polynomial(const std::vector<double>& coeff, int index, double normalized) const {
    double value = coeff[coeff.size()-6+index];
    for (int degree = static_cast<int>(coeff.size()/6)-2; degree >= 0; --degree) {
        value = coeff[6*degree+index] + normalized*value;
    }
    return value;
}

Vec Problem::tip_slope(const Dual& travel, int rod) const {
    const double normalized = travel.value/p.delta_max;
    Vec result;
    for (int i = 0; i < 3; ++i) {
        const int index = 3*rod+i;
        result[i] = {polynomial(kinematics_first, index, normalized),
                     polynomial(kinematics_second, index, normalized)*travel.gradient};
    }
    return result;
}

Sample Problem::sample(const Grid& grid, int segment, int node) const {
    Sample state;
    state.position = sample_vector(grid, segment, node, 0);
    state.velocity = sample_vector(grid, segment, node, 1);
    state.travel = sample_field(grid, segment, node, 0, 3);
    state.travel_rate = sample_field(grid, segment, node, 1, 3);
    state.heading_rate = sample_field(grid, segment, node, 1, 4);
    const Vec force = sample_vector(grid, segment, node, 2)+Vec{0., 0., p.gravity};
    state.frame.thrust = norm(force, 1.e-16);

    const Dual yaw = sample_field(grid, segment, node, 0, 4);
    const double cosine = std::cos(yaw.value), sine = std::sin(yaw.value);
    const Vec heading{Dual(cosine, -sine*yaw.gradient), Dual(sine, cosine*yaw.gradient), 0.};
    state.frame.heading_side = {-heading[1], heading[0], 0.};

    Rotation& r = state.frame.rotation;
    r[2] = force/state.frame.thrust;
    const Vec lateral = cross(r[2], heading);
    state.frame.lateral_length = norm(lateral, 1.e-16);
    r[1] = lateral/state.frame.lateral_length;
    r[0] = cross(r[1], r[2]);

    const double normalized = state.travel.value/p.delta_max;
    const Vec vertical{r[0][2], r[1][2], r[2][2]};
    for (int rod = 0; rod < 2; ++rod) {
        for (int channel = 0; channel < 3; ++channel) {
            const int index = 3*rod+channel;
            state.tips[rod][channel] = {polynomial(kinematics, index, normalized),
                                       polynomial(kinematics_first, index, normalized)*state.travel.gradient};
        }
        state.heights[rod] = state.position[2]+dot(vertical, state.tips[rod]);
    }
    state.gap = absolute(state.tips[1][1]-state.tips[0][1]);
    return state;
}

struct ProjectionRange {
    Dual low, high;

    void include(const Dual& projection, int vertex) {
        if (vertex == 0 || projection.value < low.value) low = projection;
        if (vertex == 0 || projection.value > high.value) high = projection;
    }
};

void Problem::safety(const Sample& state, int segment, int node,
                     const PhysicalWriter* writer, Objective* cost) const {
    if (!p.planes_per_segment && !p.obstacles) return;
    std::array<Vec, 8> world_vertices;
    for (int i = 0; i < 8; ++i) {
        world_vertices[i] = state.position+rotate(state.frame.rotation, collision_vertices[i]);
    }

    const auto emit = [&](Group group, int row, const Dual& margin) {
        if (writer) writer->put(group, row, margin);
        if (cost) cost->penalize(coupled_clearance, -margin, 3.e9);
    };

    for (int plane = 0; plane < p.planes_per_segment; ++plane) {
        const double* halfspace = &planes[4*(segment*p.planes_per_segment+plane)];
        ProjectionRange support;
        for (int i = 0; i < 8; ++i) support.include(dot_fixed(world_vertices[i], halfspace), i);
        emit(layout.corridor[segment], node*p.planes_per_segment+plane, halfspace[3]-support.high);
    }

    if (!p.obstacles) return;
    // The iterative Python check uses the fixed box axes and vehicle face normals.
    std::array<ProjectionRange, 6> bounds;
    const auto axis = [&](int i) -> const Vec& { return i < 3 ? obstacle_axes[i] : state.frame.rotation[i-3]; };
    for (int i = 0; i < 6; ++i) {
        for (int v = 0; v < 8; ++v) bounds[i].include(dot(world_vertices[v], axis(i)), v);
    }

    for (int box = 0; box < p.obstacles; ++box) {
        std::array<Dual, 6> positive_gaps, negative_gaps;
        for (int i = 0; i < 6; ++i) {
            ProjectionRange other;
            for (int v = 0; v < 8; ++v) {
                other.include(dot_fixed(axis(i), &obstacles[24*box+3*v]), v);
            }
            positive_gaps[i] = bounds[i].low-other.high;
            negative_gaps[i] = other.low-bounds[i].high;
        }

        Dual best = positive_gaps[0];
        for (const auto& gap : positive_gaps) if (gap.value > best.value) best = gap;
        for (const auto& gap : negative_gaps) if (gap.value > best.value) best = gap;
        emit(layout.obstacles[box][segment], node, best-.005);
    }
}

void Problem::physical(double* values, double* jacobian, bool condensed) {
    prepare(hard);
    const PhysicalWriter writer{condensed ? full_values.data() : values,
                                condensed ? full_jacobian.data() : jacobian};
    for (int segment = 0; segment < 4; ++segment) {
        for (int node = 0; node < hard.count(); ++node) {
            const Sample state = sample(hard, segment, node);
            for (int rod = 0; rod < 2; ++rod) {
                writer.put(layout.height[segment], 2*node+rod, state.heights[rod]-p.table);
            }
            writer.put(layout.low_thrust[segment], node, state.frame.thrust-.5);
            writer.put(layout.high_thrust[segment], node, p.thrust_limit[segment]-state.frame.thrust);
            if (segment < 2) {
                writer.put(layout.gap[segment], node, state.gap-p.width-p.open_clearance);
            }
            if (segment == 2 && node == hard.count()-1) {
                writer.put(layout.firm[0], 0, std::min(p.delta_max-.001, p.finish[3])-state.travel);
                writer.put(layout.firm[1], 0, dot_fixed(state.velocity, p.axis)-p.firm_min_forward_speed);
                writer.put(layout.firm[2], 0, state.travel_rate);
            }
            safety(state, segment, node, &writer, nullptr);
        }

        for (int control = 0; control < kHullControls; ++control) {
            const auto basis = hull.row(control);
            const Dual yaw = evaluate_basis(basis, segment, 1, 4);
            writer.put(layout.yaw_upper[segment], control, p.yaw_rate_limit-yaw);
            writer.put(layout.yaw_lower[segment], control, p.yaw_rate_limit+yaw);
            if (segment < 2) {
                const Vec velocity{evaluate_basis(basis, segment, 1, 0),
                                   evaluate_basis(basis, segment, 1, 1),
                                   evaluate_basis(basis, segment, 1, 2)};
                writer.put(layout.speed[segment], control, p.approach_speed_limit-norm(velocity, 0., 1.e-12));
            }
        }
    }
    if (condensed) {
        int offset = 0;
        for (std::size_t group = 0; group < layout.group_widths.size(); ++group) {
            const int limit = offset+layout.group_widths[group];
            double minimum = full_values[offset];
            for (int row = offset+1; row < limit; ++row) {
                if (full_values[row] < minimum || std::isnan(full_values[row])) minimum = full_values[row];
            }
            const double threshold = minimum+kActiveRowTolerance*std::max(1., std::abs(minimum));
            int row = offset;
            while (row+1 < limit && full_values[row] > threshold) ++row;
            values[group] = minimum;
            std::copy_n(full_jacobian.data()+row*kParams, kParams, jacobian+group*kParams);
            offset = limit;
        }
    }
}

void Problem::objective(Grid& grid, double* values, double* jacobian, double* report) {
    prepare(grid);
    Objective cost(report, p.obstacles || p.planes_per_segment, p.alignment != 0.);
    const double weights[] = {1., 1., 1., .15, .03};
    const double position_tolerance[] = {.006, .010, .010};
    const Vec contact_center = constant(p.contact_center);

    for (int segment = 0; segment < 4; ++segment) {
        // Three Gauss nodes integrate the squared quadratic jerk exactly.
        Dual energy(5.);
        for (int node = 0; node < 3; ++node) {
            for (int channel = 0; channel < kChannels; ++channel) {
                const Dual jerk = evaluate_basis(jerk_basis.row(node), segment, 3, channel);
                const double weight = jerk_weights[node]*weights[channel];
                energy.value += .5*weight*jerk.value*jerk.value;
                energy.gradient += (weight*jerk.value)*jerk.gradient;
            }
        }
        cost.total = cost.total+energy*duration[segment];
        cost.total.gradient[12+segment] += duration[segment]*energy.value;

        for (int node = 0; node < grid.count(); ++node) {
            const Sample state = sample(grid, segment, node);
            const Rotation& r = state.frame.rotation;
            const double quadrature = duration[segment]*grid.weights[node];
            const bool first = node == 0, last = node == grid.count()-1;
            const auto penalize = [&](ReportEntry entry, const Dual& margin, double weight) {
                cost.penalize(entry, margin, weight, quadrature, segment);
            };

            penalize(yaw_rate, absolute(state.heading_rate)-p.yaw_rate_limit, 2.e5);
            safety(state, segment, node, nullptr, &cost);
            for (const Dual& height : state.heights) penalize(table_clearance, p.table-height, 2.e8);
            penalize(minimum_thrust, .5-state.frame.thrust, 2.e4);
            penalize(maximum_thrust, state.frame.thrust-p.thrust_limit[segment], 2.e4);
            penalize(winch_travel, -state.travel, 4.e8);
            penalize(winch_travel, state.travel-p.delta_max, 4.e8);
            penalize(winch_speed, absolute(state.travel_rate)-p.v_max, 3.e8);

            if (segment < 2) {
                penalize(approach_gap, p.width+p.open_clearance-state.gap, 2.e7);
                penalize(approach_pitch, -r[0][2]-std::sin(25.*std::acos(-1.)/180.), 4.e4);
                Dual speed = norm(state.velocity, 0., 1.e-9);
                speed.value = std::max(speed.value, 1.e-9);
                penalize(approach_speed, speed-p.approach_speed_limit, 2.e5);
            }

            if (segment == 1 || segment == 2) {
                const Vec rod_center = (state.tips[0]+state.tips[1])*.5;
                const Vec displacement = state.position-contact_center+rotate(r, rod_center);
                const Dual axial = dot_fixed(displacement, p.axis);
                if (segment == 1) {
                    cost.penalize(entry_corridor, absolute(dot_fixed(displacement, p.side))-.018+.20*axial, 2.e6);
                    if (last) {
                        for (int i = 0; i < 3; ++i) {
                            cost.penalize(contact_position,
                                          absolute(displacement[i]-p.contact_axial_offset*p.axis[i])
                                          -position_tolerance[i], 5.e7);
                        }
                        cost.penalize(entry_gap_at_contact, state.gap-p.width-p.entry_clearance, 8.e7);
                    }
                } else {
                    const Dual axial_allowance = p.capture_axial_limit+12.*positive(p.width-state.gap);
                    penalize(capture_axial, axial-axial_allowance, 3.e9);
                    Dual time(grid.u[node]*duration[segment]);
                    time.gradient[12+segment] = time.value;
                    const Dual progress = time.value < p.capture_time ? time*(1./p.capture_time) : Dual(1.);
                    const Dual capture_limit = p.width+p.open_clearance
                        - progress*(p.open_clearance+p.capture_compression);
                    penalize(capture_gap, state.gap-capture_limit, 3.e9);

                    const Vec heading{state.frame.heading_side[1], -state.frame.heading_side[0], 0.};
                    const Vec z_rate = unit_rate(r[2], state.frame.thrust, sample_vector(grid, segment, node, 3));
                    const Vec lateral_rate = cross(z_rate, heading)
                        + cross(r[2], state.frame.heading_side*state.heading_rate);
                    const Vec y_rate = unit_rate(r[1], state.frame.lateral_length, lateral_rate);
                    const Vec x_rate = cross(y_rate, r[2])+cross(r[1], z_rate);
                    const Vec vertical{r[0][2], r[1][2], r[2][2]};
                    const Vec rotation_rate{x_rate[2], y_rate[2], z_rate[2]};
                    const Vec rod_rate = ((tip_slope(state.travel, 0)+tip_slope(state.travel, 1))*.5)
                        * state.travel_rate;
                    const Dual tip_speed = state.velocity[2]+dot(rotation_rate, rod_center)+dot(vertical, rod_rate);
                    penalize(clamp_vertical_speed, absolute(tip_speed)-(.075+.4*p.carry_risk), 1.2e5);

                    if (p.alignment) {
                        const Vec tip_center = state.position-constant(p.center)+rotate(r, rod_center);
                        penalize(clamp_lateral, absolute(dot_fixed(tip_center, p.side)), 3.e7*p.alignment);
                        if (first) {
                            cost.penalize(contact_closing_speed, .14-state.travel_rate, 2.e5*p.alignment);
                        }
                    }

                    Dual lift_progress = (time-p.capture_time)*(1./.35);
                    if (lift_progress.value <= 0.) lift_progress = Dual(0.);
                    if (lift_progress.value >= 1.) lift_progress = Dual(1.);
                    const Dual lift = (.08*p.carry_risk)*(lift_progress*lift_progress);
                    const Dual height = (state.heights[0]+state.heights[1])*.5-p.contact_center[2]-lift;
                    penalize(clamp_height, absolute(height)-.012, 2.e7);
                    penalize(contact_tilt, std::cos(32.*std::acos(-1.)/180.)-r[2][2], 5.e4);

                    if (first) {
                        for (int i = 0; i < 3; ++i) {
                            cost.penalize(contact_speed, absolute(state.velocity[i]-p.speed*p.axis[i])
                                          -p.contact_speed_tolerance, 1.e6);
                        }
                        Dual dwell(p.clamp_duration-duration[segment]);
                        dwell.gradient[12+segment] = -duration[segment];
                        cost.penalize(clamp_duration, dwell, 2.e3);
                    }
                    if (last) cost.penalize(firm_gap, state.gap-p.width+(p.grip_compression-.001), p.firm_gap_weight);
                }
            }

            if (segment == 3) {
                penalize(retreat_reverse_speed, p.lift_min_forward_speed-dot_fixed(state.velocity, p.axis)-.005, 5.e5);
            }
        }
    }
    write_row(0, cost.total, values, jacobian);
}

void Problem::evaluate(const double* params, int mode, double* values, double* jacobian, double* report) {
    build_trajectory(params);
    if (mode == GRAB_PHYSICAL || mode == GRAB_CONDENSED) {
        physical(values, jacobian, mode == GRAB_CONDENSED);
    } else {
        objective(mode == GRAB_VIOLATIONS ? hard : regular, values, jacobian,
                  mode == GRAB_VIOLATIONS ? report : nullptr);
    }
}

}  // namespace

extern "C" {

int grab_abi_version() { return 1; }

void* grab_problem_create(const GrabProblemConfig* config) {
    if (!config || config->parameters.samples < 2 || config->parameters.hard_samples < 2
        || config->parameters.kinematics_count < 1 || config->parameters.planes_per_segment < 0
        || config->parameters.obstacles < 0) return nullptr;
    if (!config->kinematics || !config->kinematics_first || !config->kinematics_second
        || !config->collision_vertices || !config->u || !config->weights || !config->basis
        || !config->hard_u || !config->hard_weights || !config->hard_basis
        || !config->hermite || !config->jerk_gram || !config->jerk_basis || !config->jerk_weights
        || !config->velocity_hull || (config->parameters.planes_per_segment && !config->planes)
        || (config->parameters.obstacles && (!config->obstacle_vertices || !config->obstacle_axes))) {
        return nullptr;
    }
    try {
        return new Problem(*config);
    } catch (...) {
        return nullptr;
    }
}

void grab_problem_destroy(void* problem) { delete static_cast<Problem*>(problem); }

int grab_problem_rows(const void* problem, int mode) {
    if (!problem) return -1;
    const auto& layout = static_cast<const Problem*>(problem)->layout;
    if (mode == GRAB_PHYSICAL) return layout.rows;
    if (mode == GRAB_CONDENSED) return static_cast<int>(layout.group_widths.size());
    return (mode == GRAB_OBJECTIVE || mode == GRAB_VIOLATIONS) ? 1 : -1;
}

int grab_problem_evaluate(void* problem, const double* params, int mode,
                          double* values, double* jacobian, double* report) {
    if (!problem || !params || !values || !jacobian || mode < GRAB_OBJECTIVE || mode > GRAB_CONDENSED
        || (mode == GRAB_VIOLATIONS && !report)) return -1;
    try {
        static_cast<Problem*>(problem)->evaluate(params, mode, values, jacobian, report);
        return 0;
    } catch (...) {
        return -1;
    }
}

int grab_problem_winch_constraints(void* problem, const double* params, int condition_start,
                                   double* margins, double* jacobian) {
    if (!problem || !params || !margins || !jacobian) return -1;
    try {
        static_cast<Problem*>(problem)->winch(params, condition_start != 0, margins, jacobian);
        return 0;
    } catch (...) {
        return -1;
    }
}

int grab_problem_trajectory(void* problem, const double* params, double* durations,
                            double* coefficients, double* jacobian) {
    if (!problem || !params || !durations || !coefficients || !jacobian) return -1;
    try {
        static_cast<Problem*>(problem)->trajectory(params, durations, coefficients, jacobian);
        return 0;
    } catch (...) {
        return -1;
    }
}

}  // extern "C"
