#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <iostream>

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

using namespace Eigen;
typedef Eigen::Triplet<double> T;

// Function to convert RGB to grayscale
MatrixXd convertToGrayscale(const MatrixXd& red, const MatrixXd& green,
                            const MatrixXd& blue) {
  return 0.299 * red + 0.587 * green + 0.114 * blue;
}

int main(int argc, char* argv[]) {

  /****************************************************************************************************************
   * TASK N. 1
   ****************************************************************************************************************/

  const char* input_image_path = "./uma.jpg";

  // Load the image using stb_image
  int width, height, channels;

  // NOTE: the image is being uploaded as RGB and then converted to greyscale
  unsigned char* image_data = stbi_load(input_image_path, &width, &height, &channels, 3);  // Force load as RGB

  if (!image_data) {
    std::cerr << "Error: Could not load image " << input_image_path << std::endl;
    return 1;
  }

  std::cout << "Image loaded: " << width << "x" << height << " with " << channels << " channels." << std::endl;

  // Prepare Eigen matrices for each RGB channel
  MatrixXd red(height, width), green(height, width), blue(height, width);

  // Fill the matrices with image data
  for (int i = 0; i < height; ++i) {
    for (int j = 0; j < width; ++j) {
      int index = (i * width + j) * 3;  // 3 channels (RGB)
      red(i, j) = static_cast<double>(image_data[index]) / 255.0;
      green(i, j) = static_cast<double>(image_data[index + 1]) / 255.0;
      blue(i, j) = static_cast<double>(image_data[index + 2]) / 255.0;
    }
  }

  // Free memory!!!
  stbi_image_free(image_data);

  // Create a grayscale matrix
  MatrixXd gray = convertToGrayscale(red, green, blue);

  Matrix<unsigned char, Dynamic, Dynamic> grayscale_image(height, width);
  // Use Eigen's unaryExpr to map the grayscale values (0.0 to 1.0) to 0 to 255
  grayscale_image = gray.unaryExpr([](double val) -> unsigned char {
    return static_cast<unsigned char>(val * 255.0);
  });

  // Save the greyscale image using stb_image_write
  const std::string output_normal_image_path = "output_normal.png";
  if (stbi_write_png(output_normal_image_path.c_str(), width, height, 1,
                     grayscale_image.data(), width) == 0) {
    std::cerr << "Error: Could not save noised image" << std::endl;

    return 1;
  }


  /****************************************************************************************************************
   * TASK N. 2
   ****************************************************************************************************************/

  // Defining a random matrix and scaling it correctly
  MatrixXd m = MatrixXd::Random(height,width);
  Matrix<unsigned char, Dynamic, Dynamic, RowMajor> noise(height, width);

  noise = m.unaryExpr([](double val) -> unsigned char {
    return static_cast<unsigned char>(val*40);
  });

  // Adding it to the original image: a for loop must be employed since otherwise
  // there may be over or underflow
  // FIX THIS
  Matrix<unsigned char, Dynamic, Dynamic, RowMajor> grayscale_image_noised(height, width);
  grayscale_image_noised = grayscale_image + noise;
  

  // Save the noised image using stb_image_write
  const std::string output_image_path = "output_grayscale_noised.png";
  if (stbi_write_png(output_image_path.c_str(), width, height, 1,
                     grayscale_image_noised.data(), width) == 0) {
    std::cerr << "Error: Could not save noised image" << std::endl;

    return 1;
  }

  std::cout << "Noised image saved to " << output_image_path << std::endl;

  /****************************************************************************************************************
   * TASK N. 3
   ****************************************************************************************************************/
  
  // Creating the new vectors and assigning the stretched matrices
  Vector<unsigned char, Dynamic> v(height*width), w(height*width);

  for (int i = 0; i < height; i++){
    for (int j = 0; j < width; j++){
      v(i * width + j) = grayscale_image(i, j);
      w(i * width + j) = grayscale_image_noised(i, j);
    }
  }

  // Printing the norm of v
  std::cout << "Norm of v: " << v.norm() << std::endl;

  /****************************************************************************************************************
   * TASK N. 4
   ****************************************************************************************************************/
  
  // Constructing the convolution matrix A_1
  SparseMatrix<double> A_1(height*width, height*width);

  for (int block_i = 0; block_i < height; block_i++){
    for (int block_j = 0; block_j < height; block_j++){
      for (int i = 0; i < width; i++){
        // Off-diagonal elements/non-central pixel
        if (i != 0 && i != width - 1){
          A_1.coeffRef(i + block_i, i - 1 + block_j) = 1/8;
          A_1.coeffRef(i + block_i, i + 1 + block_j) = 1/8;
        }
        
        // Diagonal elements/central pixel
        A_1.coeffRef(i + block_i, i + 1 + block_j) = 2/8;
      }
    }
  }
  A_1.makeCompressed();

  std::cout << "Number of non-zero entries is " << A_1.nonZeros() << std::endl;

  /****************************************************************************************************************
   * TASK N. 5
   ****************************************************************************************************************/
  // Converting w into the correct type
  VectorXd w1(height*width);
  for (int i = 0; i < height*width; i++){
    w1(i) = static_cast<double>(v(i));
  }

  // Applying the convolution
  VectorXd convolved_image_stretched = A_1*w1;
  
  // Reshaping the vector into a matrix
  Matrix<unsigned char, Dynamic, Dynamic> convolved_image(height, width);
  
  for (int i = 0; i < height; i++){
    for (int j = 0; j < width; j++){
      convolved_image(i, j) = static_cast<unsigned char>(convolved_image_stretched(i*width + j));
    }
  }
  
  // Save the noised image using stb_image_write
  const std::string output_convolved_image_path = "output_convolved_noised.png";
  if (stbi_write_png(output_convolved_image_path.c_str(), width, height, 1,
                     convolved_image.data(), width) == 0) {
    std::cerr << "Error: Could not save convolved noised image" << std::endl;

    return 1;
  }

  std::cout << "Convolved noised image saved to " << output_convolved_image_path << std::endl;
  
  return 0;
}