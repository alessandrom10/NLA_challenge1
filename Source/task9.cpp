/**
 * tasks 9 (by Aldas) - used to read the result from LIS solver (task 8).
 * Note: Code from labs is used here (for example, to read the image)
 * 
 * NOTE: You have to execute task8.c before running this
 * 
 * to compile and run:
 *     g++ -I ${mkEigenInc} task9.cpp -o a.out
 *     ./a.out
 */

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <iostream>
#include "utils.hpp"

using namespace Eigen;

int main(int argc, char* argv[]) {
    VectorXd x_gs = load_vectorXd("../Matrices/task8_sol-GS.txt");
    VectorXd x_bicgstab_ilu = load_vectorXd("../Matrices/task8_sol-BiCGSTAB-ILU.txt"); // used to double-check the result

    std::cout << "Is GS solution same as BiCGSTAB solution? " << bool_str(x_gs.isApprox(x_bicgstab_ilu, 1e-10)) << std::endl;

    // for (int i = 0; i < 10; i++) 
    //     std::cout << "x(" << i << ") = "<< x_gs(i) << "  |  " << x_bicgstab_ilu(i) << std::endl;

    int height = 500, width = 456; // same as uma.jpg
    DoubleMatrix image = matrix_from_vector(x_gs, height, width);
    save_image(image, "../Pictures/task9.png");

    return 0;
}
