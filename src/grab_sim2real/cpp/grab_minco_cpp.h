#ifndef GRAB_MINCO_CPP_H
#define GRAB_MINCO_CPP_H

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GrabProblemParameters {
    int samples, hard_samples, kinematics_count, planes_per_segment, obstacles;
    double start[15], finish[15];  /* position, velocity, acceleration, each in XYZ/spool/yaw order */
    double center[3], contact_center[3], axis[3], side[3], thrust_limit[4];
    double gravity, speed, approach_speed_limit, lift_min_forward_speed, firm_min_forward_speed;
    double carry_risk, table, width, contact_axial_offset, clamp_duration, firm_gap_weight;
    double contact_speed_tolerance, yaw_rate_limit, alignment, open_clearance, entry_clearance;
    double grip_compression, capture_compression, capture_time, capture_axial_limit, delta_max, v_max;
} GrabProblemParameters;

typedef struct GrabProblemConfig {
    GrabProblemParameters parameters;
    /* Row-major arrays, copied during create. */
    /* Polynomial coefficients: [degree + 1, 2 rods, 3 coordinates]. */
    const double *kinematics, *kinematics_first, *kinematics_second;
    /* Geometry: [4, planes_per_segment, 4], [obstacles, 8, 3], [3, 3], [8, 3]. */
    const double *planes, *obstacle_vertices, *obstacle_axes, *collision_vertices;
    /* Each grid: n nodes, n trapezoidal weights, and [4*n, 6] basis rows. */
    const double *u, *weights, *basis, *hard_u, *hard_weights, *hard_basis;
    /* Constant matrices: [6, 6], [6, 6], [3, 6], [3], [40, 6]. */
    const double *hermite, *jerk_gram, *jerk_basis, *jerk_weights, *velocity_hull;
} GrabProblemConfig;

enum GrabEvaluationMode {
    GRAB_OBJECTIVE = 0, GRAB_VIOLATIONS = 1, GRAB_PHYSICAL = 2, GRAB_CONDENSED = 3
};

int grab_abi_version(void);
void* grab_problem_create(const GrabProblemConfig* config);
void grab_problem_destroy(void* problem);
int grab_problem_rows(const void* problem, int mode);
/* params: 19; gradient/Jacobian: [grab_problem_rows(problem, mode), 19].
 * GRAB_VIOLATIONS also writes 24 report entries in the order defined by the bridge.
 * Use a separate handle for each concurrent caller. */
int grab_problem_evaluate(void* problem, const double* params, int mode,
                          double* values, double* jacobian, double* report);
int grab_problem_winch_constraints(void* problem, const double* params, int condition_start,
                                   double* margins, double* jacobian);
/* Shape of the output arrays: [4], [4,6,5], and [4,6,5,19]. */
int grab_problem_trajectory(void* problem, const double* params, double* durations,
                            double* coefficients, double* jacobian);

#ifdef __cplusplus
}
#endif
#endif
