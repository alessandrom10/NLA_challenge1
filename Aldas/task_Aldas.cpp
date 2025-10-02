/**
 * tasks 6-7 (by Aldas) - computing filter H_sh1, and applying it
 * Note: Code from labs is used here (for example, to read the image)
 */

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <iostream>
#include "utils.hpp"

using namespace Eigen;

int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <image_path>" << std::endl;
        return 1;
    }

    const char* input_image_path = argv[1];

    ImageMatrix image = load_image_to_matrix(input_image_path);
    
    // std::cout << image.rows() << " rows and " << image.cols() << std::endl;

    Matrix3d sharpening_filter; // H_sh1 from the challenge description
    sharpening_filter << 0, -2, 0,
                         -2, 9, -2,
                         0, -2, 0;

    ImageMatrix result1 = apply_filter(image, sharpening_filter);

    SparseMatrix<double> A2 = construct_filter_matrix(image.rows(), image.cols(), sharpening_filter);
    export_matrix("Matrixes/A2.mtx", A2);

    std::cout << "Non zero matrices of A2: " << A2.nonZeros() << std::endl;
    std::cout << "Is A2 symmetric: " << (is_matrix_symmetric(A2) ? "true" : "false") << std::endl; 

    VectorXd v = vector_from_matrix(image);
    VectorXd result2_vector = clamp_values(A2 * v, 0., 255.);

    ImageMatrix result2 = matrix_from_vector(result2_vector, image.rows(), image.cols());

    save_image(result1, "Pictures/test_img1.png");
    save_image(result2, "Pictures/test_img2.png");

    std::cout << "Both ways produced similar result: " << (result1.isApprox(result2, 0) ? "true" : "false") << std::endl;

    return 0;
}
