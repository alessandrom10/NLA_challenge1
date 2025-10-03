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
    VectorXd x = load_vectorXd("task8_sol.txt");

    for (int i = 0; i < 10; i++) 
        std::cout << "x(" << i << ") = "<< x(i) << std::endl;

    x = clamp_values(x, 0., 255.);
    int height = 500, width = 456; // same as uma.jpg

    ImageMatrix image = matrix_from_vector(x, height, width);

    save_image(image, "Pictures/task9_img.png");

    return 0;
}
