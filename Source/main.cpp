/**
 * Tasks 1 to 7 (up until the one which requires LIS).
 * Compilation and running: 
 *   g++ -I ${mkEigenInc} task_1_to_7.cpp -o a.out
 *   ./a.out
 */

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <iostream>
#include "utils.hpp"

using namespace Eigen;
typedef Eigen::Triplet<double> T;

int main(int argc, char* argv[]) {

  /****************************************************************************************************************
   * TASK N. 1
   ****************************************************************************************************************/

  print_task_start(1);

  DoubleMatrix image = load_image_to_matrix("../Pictures/uma.jpg");
  int height = image.rows();
  int width = image.cols();

  // NOTE: below couts are commented as `load_image_to_matrix` already prints the info.
  // std::cout << "Image uma.jpg loaded." << std::endl;
  // std::cout << "    Height: " << height << std::endl;
  // std::cout << "    Width:  " << width << std::endl;

  /****************************************************************************************************************
   * TASK N. 2
   ****************************************************************************************************************/

  print_task_start(2);

  // Defining a random matrix and scaling it to the range [-40, +40]
  DoubleMatrix noise = DoubleMatrix::Random(height,width) * 40.;
  DoubleMatrix noised_image = image + noise;

  // NOTE: clamping to [0, 255] is done inside save_image
  // save_image(noise, "../Pictures/task2_noise.png"); 
  save_image(noised_image, "../Pictures/task2_noised_image.png");

  /****************************************************************************************************************
   * TASK N. 3
   ****************************************************************************************************************/

  print_task_start(3);

  VectorXd v = vector_from_matrix(image);
  VectorXd w = vector_from_matrix(noised_image);

  export_vectorXd("../Matrices/w.mtx", w); // used later for task 8 (LIS solver)

  std::cout << "Number of entries of v: " << v.rows() << std::endl;
  std::cout << "Number of entries of w: " << w.rows() << std::endl;
  std::cout << "M x N = " << height * width << std::endl;
  
  std::cout << "Norm of v: " << v.norm() << std::endl;

  /****************************************************************************************************************
   * TASK N. 4
   ****************************************************************************************************************/
  
  print_task_start(4);

  // Constructing the convolution matrix A_1
  SparseMatrix<double, RowMajor> A_1(height*width, height*width);

  std::vector<T> tripletList;
  // The number of non-zero entries is calculated thinking about blocks.
  // Each block is a square of size width, thus there are height blocks per side.
  // This means that there are height blocks for the main diagonal, and height - 1 for the minor ones.
  // The main diagonal block has ((3-1) * 2) + (3 * (width - 2)) non-zeros;
  // the minor ones have ((2-1) * 2) + (2 * (width - 2)).
  // These number arise from the number of non-zero entries in the convolution filter
  // in the respective rows
  tripletList.reserve(((3-1)*2 + 3*(width-2))*height + ((2-1)*2 + 2*(width-1))*(height-1));

  for(int i=0; i<height*width; i++) {
    // Main tri-diagonal
    tripletList.push_back(T(i, i, 1./4.));
    if (i % width != 0){
      tripletList.push_back(T(i, i-1, 1./8.));
    }
    if ((i + 1) % width != 0){
      tripletList.push_back(T(i, i+1, 1./8.));
    }

    // Lower bi-diagonal
    if (i >= width){
      tripletList.push_back(T(i, i - width, 1./8.));
    }
    if (i >= width && i % width != 0){
      tripletList.push_back(T(i, i - width - 1, 1./8.));
    }

    // Upper bi-diagonal
    if (i < height * width - width){
      tripletList.push_back(T(i, i + width, 1./8.));
    }
    if (i < height * width - width && (i + 1) % width != 0){
      tripletList.push_back(T(i, i + width + 1, 1./8.));
    }
  }

  A_1.setFromTriplets(tripletList.begin(), tripletList.end());
  A_1.makeCompressed();   // this is necessary for using A_1 in other operations

  std::cout << "Number of non-zero entries is " << A_1.nonZeros() << std::endl;

  // Below is a check to see if this construction and the construction from the util function
  // (that we wrote later) coincide.
  Matrix3d H_av_1_filter;
  H_av_1_filter << 1, 1, 0, 
                   1, 2, 1,
                   0, 1, 1;
  H_av_1_filter /= 8.;
  SparseMatrix<double> A_1_tmp = construct_filter_matrix(height, width, H_av_1_filter);

  std::cout << "Is A_1 and A_1_tmp equal? " << bool_str(A_1.isApprox(A_1_tmp, 1e-10)) << std::endl;


  /****************************************************************************************************************
   * TASK N. 5
   ****************************************************************************************************************/ 

  print_task_start(5);

  VectorXd task_5_image_vector = A_1 * w;
  DoubleMatrix task_5_image_matrix = matrix_from_vector(task_5_image_vector, height, width);
  save_image(task_5_image_matrix, "../Pictures/task5.png");

  /****************************************************************************************************************
   * TASK N. 6
   ****************************************************************************************************************/ 

  print_task_start(6);

  Matrix3d sharpening_filter; // H_sh1 from the challenge description
  sharpening_filter << 0, -2, 0,
                       -2, 9, -2,
                       0, -2, 0;

  SparseMatrix<double> A2 = construct_filter_matrix(image.rows(), image.cols(), sharpening_filter);
  export_matrix("../Matrices/A2.mtx", A2); // used for task 8 (LIS solver)

  std::cout << "Non zeroes of A2: " << A2.nonZeros() << std::endl;
  std::cout << "Is A2 symmetric:  " << bool_str(is_matrix_symmetric(A2)) << std::endl; 

  /****************************************************************************************************************
   * TASK N. 7
   ****************************************************************************************************************/ 

  print_task_start(7);

  DoubleMatrix result1 = apply_filter(image, sharpening_filter); // just to test the actual result
  VectorXd result2_vector = A2 * v;
  DoubleMatrix result2 = matrix_from_vector(result2_vector, image.rows(), image.cols());

  // save_image(result1, "../Pictures/task7_tmp.png");
  save_image(result2, "../Pictures/task7.png");

  std::cout << "Both ways produced similar result: " << (result1.isApprox(result2, 1e-10) ? "true" : "false") << std::endl;

  /****************************************************************************************************************
  * TASK 10
  ****************************************************************************************************************/

  print_task_start(10);

  // Define edge detection kernel H_{ed2} (Sobel vertical)
  Matrix3d H_ed2;
  H_ed2 << -1, -2, -1,
            0,  0,  0,
            1,  2,  1;

  SparseMatrix<double> A3 = construct_filter_matrix(height, width, H_ed2);

  std::cout << "Number of non-zero entries in A3: " << A3.nonZeros() << std::endl;
  std::cout << "Is A3 symmetric? " << bool_str(is_matrix_symmetric(A3)) << std::endl;

  /****************************************************************************************************************
  * TASK 11
  ****************************************************************************************************************/

  print_task_start(11);

  // Apply the edge detection filter
  VectorXd task11_result_vector = A3 * v;

  // Convert back to matrix
  DoubleMatrix task11_result_matrix = matrix_from_vector(task11_result_vector, height, width);

  // Save the resulting image
  save_image(task11_result_matrix, "../Pictures/task11_edge_detected.png");

  // NOTE: below is a check with a straightforward filter application, to check if result is correct
  DoubleMatrix edge_filtered_2 = apply_filter(image, H_ed2);
  std::cout << "Is task11_result_vector and edge_filtered_2 the same? ";
  std::cout << bool_str(task11_result_matrix.isApprox(edge_filtered_2, 1e-10)) << std::endl;

  /****************************************************************************************************************
  * TASK 12
  ****************************************************************************************************************/

  print_task_start(12);

  // Construct 3I + A3 as a SparseMatrix
  SparseMatrix<double> I(height * width, height * width);
  I.setIdentity();
  SparseMatrix<double> system_matrix = 3.0 * I + A3;

  // BiCGSTAB iterative solver
  BiCGSTAB<SparseMatrix<double>, IncompleteLUT<double>> solver;  // preconditioned
  solver.setTolerance(1e-8);
  solver.compute(system_matrix);

  // Solve
  VectorXd y = solver.solve(w);

  // Report iteration count and final residual
  std::cout << "BiCGSTAB iterations:     " << solver.iterations() << std::endl;
  std::cout << "Final relative residual: " << solver.error() << std::endl;

  /****************************************************************************************************************
  * TASK 13
  ****************************************************************************************************************/

  print_task_start(13);

  DoubleMatrix y_matrix = matrix_from_vector(y, height, width);
  save_image(y_matrix, "../Pictures/task13_y_image.png");

  return 0;
}