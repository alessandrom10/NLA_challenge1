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
  unsigned char* image_data = stbi_load(input_image_path, &width, &height,
                                        &channels, 3);  // Force load as RGB
  if (!image_data) {
    std::cerr << "Error: Could not load image " << input_image_path
              << std::endl;
    return 1;
  }

  std::cout << "Image loaded: " << width << "x" << height << " with "
            << channels << " channels." << std::endl;

  // Prepare Eigen matrices for each RGB channel
  Matrix<double, Dynamic, Dynamic, RowMajor> red(height, width), green(height, width), blue(height, width);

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
  Matrix<double, Dynamic, Dynamic, RowMajor> gray = convertToGrayscale(red, green, blue);

  Matrix<unsigned char, Dynamic, Dynamic, RowMajor> grayscale_image(height, width);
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
  Matrix<double, Dynamic, Dynamic, RowMajor> m = MatrixXd::Random(height,width);
  Matrix<int, Dynamic, Dynamic, RowMajor> noise(height, width);

  noise = m.unaryExpr([](double val) -> int {
    return static_cast<int>(val*40);
  });

  // Adding it to the original image: a for loop must be employed since otherwise
  // there may be over or underflow
  // FIX THIS
  Matrix<unsigned char, Dynamic, Dynamic, RowMajor> grayscale_image_noised(height, width);
  for (int i = 0; i < height; i++){
    for (int j = 0; j < width; j++){
      if (static_cast<int>(grayscale_image(i, j)) + noise(i, j) < 0){
        grayscale_image_noised(i, j) = 0;
      } else if (static_cast<int>(grayscale_image(i, j)) + noise(i, j) > 255){
        grayscale_image_noised(i, j) = 255;
      } else {
        grayscale_image_noised(i, j) = grayscale_image(i, j) + noise(i, j);
      }
    }
  }
  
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

  v = grayscale_image.reshaped<RowMajor>(height*width, 1);
  w = grayscale_image_noised.reshaped<RowMajor>(height*width, 1);

  VectorXd v_double = v.unaryExpr([](unsigned char val) -> double {
    return static_cast<double>(val);
  });

  VectorXd w_double = w.unaryExpr([](unsigned char val) -> double {
    return static_cast<double>(val);
  });
  
  // Printing the norm of v
  std::cout << "Norm of v: " << v_double.norm() << std::endl;

  /****************************************************************************************************************
   * TASK N. 4
   ****************************************************************************************************************/
  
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

  /****************************************************************************************************************
   * TASK N. 5
   ****************************************************************************************************************/ 
  // Applying the convolution and exporting it to a matrix of the correct type (unsigned char)
  VectorXd convolved_image_stretched = A_1*w_double;
  Matrix<double, Dynamic, Dynamic, RowMajor> convolved_image_d = convolved_image_stretched.reshaped<RowMajor>(width, height);
  
  Matrix<unsigned char, Dynamic, Dynamic, RowMajor> convolved_image(height, width);
  convolved_image = convolved_image_d.unaryExpr([](double val) -> unsigned char {
    return static_cast<unsigned char>(val);
  });
  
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