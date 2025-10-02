#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <iostream>
#include "../Header_files/utils.hpp"  // your header file with all utility functions

using namespace Eigen;

int main(int argc, char* argv[]) {
    if(argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>" << std::endl;
        return 1;
    }

    const char* input_image_path = argv[1];

    // Load image as Eigen matrix
    ImageMatrix image = load_image_to_matrix(input_image_path);
    int height = image.rows();
    int width = image.cols();

    /****************************************************************************************************************
    * TASK 10
    ****************************************************************************************************************/

    // Define edge detection kernel H_{ed2} (Sobel vertical)
    Matrix3d H_ed2;
    H_ed2 << -1, -2, -1,
              0,  0,  0,
              1,  2,  1;

    // Construct the sparse convolution matrix A3
    SparseMatrix<double> A3 = construct_filter_matrix(height, width, H_ed2);

    // Export matrix A3
    export_matrix("../Matrixes/A3.mtx", A3);

    // Report non-zero entries
    std::cout << "Number of non-zero entries in A3: " << A3.nonZeros() << std::endl;

    // Check if symmetric
    bool symmetric = is_matrix_symmetric(A3);
    std::cout << "Is A3 symmetric? " << (symmetric ? "true" : "false") << std::endl;

    /****************************************************************************************************************
    * TASK 11
    ****************************************************************************************************************/

    // Convert image to vector v
    VectorXd v = vector_from_matrix(image);

    // Apply the edge detection filter
    VectorXd result_vector = clamp_values(A3 * v, 0., 255.);

    // Convert back to ImageMatrix
    ImageMatrix result_image = matrix_from_vector(result_vector, height, width);

    // Save the resulting image
    save_image(result_image, "../Pictures/task11_edge_detected.png");

    std::cout << "Edge detected image saved to task11_edge_detected.png" << std::endl;

    /****************************************************************************************************************
    * TASK 12
    ****************************************************************************************************************/

    // Construct 3I + A3 as a SparseMatrix
    SparseMatrix<double> I(height * width, height * width);
    I.setIdentity();
    SparseMatrix<double> system_matrix = 3.0 * I + A3;

    // Convert original image to vector w
    VectorXd w = vector_from_matrix(image);

    // BiCGSTAB iterative solver
    Eigen::BiCGSTAB<SparseMatrix<double>, Eigen::IncompleteLUT<double>> solver;  // preconditioned
    solver.setTolerance(1e-8);
    solver.compute(system_matrix);

    // Solve
    VectorXd y = solver.solve(w);

    // Report iteration count and final residual
    std::cout << "BiCGSTAB iterations: " << solver.iterations() << std::endl;
    std::cout << "Final relative residual: " << solver.error() << std::endl;

    // Optionally, save the solution for the next task
    export_vectorXd("../Matrixes/y2.mtx", y);

    /****************************************************************************************************************
    * TASK 13
    ****************************************************************************************************************/

    // Convert the solution vector y into a PNG image
    ImageMatrix y_image = matrix_from_vector(y, height, width);

    // Save the resulting image
    save_image(y_image, "../Pictures/task13_y_image.png");
    return 0;
}
