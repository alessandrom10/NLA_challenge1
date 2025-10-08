# Image Filtering and Convolution

This repository contains the implementation and performance analysis of **image filtering through convolution**.

The project explores the mathematical foundations and computational aspects of **matrix convolution** for image processing tasks such as **smoothing**, **sharpening**, and **edge detection**.  
It combines both **theoretical rigor** and **performance optimization**, showcasing efficient numerical methods and memory-aware programming practices.

---

## 🧮 Project Overview

An image is represented as a matrix $F = (f_{ij})$, while convolution filters are small matrices $H = (h_{kl})$ applied to $F$ to produce a new image $G = F * H$.  
The convolution operation is defined as:

$$
g_{ij} = \sum_{k=0}^{n-1} \sum_{l=0}^{m-1}
f_{i + k - \frac{n-1}{2},\ j + l - \frac{m-1}{2}} \, h_{kl}
$$

This project implements and benchmarks several classical convolution filters:

- **Smoothing (Blurring)** — Average filters (3×3 and 5×5)  
- **Sharpening** — High-contrast enhancement filters  
- **Edge Detection** — Sobel and Laplacian-based operators

Each filter demonstrates different numerical behaviors and highlights trade-offs between **accuracy**, **stability**, and **computational efficiency**.

---

## ⚙️ Implementation Details

The code is implemented in **C++** using the **Eigen** library for linear algebra operations.  
The project is structured to emphasize:

- **Matrix-based image representation** using `Eigen::MatrixXd`  
- **Convolution as a linear operator** (Toeplitz-matrix interpretation)  
- **Zero-padding boundary conditions**  
- **Performance optimization** through:
  - Loop ordering and memory locality
  - Reuse of intermediate computations
  - Optional multi-threading (OpenMP-ready)  
- **Export/import utilities** for images and matrices

---

## 📈 Performance Considerations

During development, particular attention was given to:

- Computational complexity and algorithmic efficiency  
- Cache locality and memory access patterns  
- The impact of loop ordering and data traversal on runtime performance  

These aspects were taken into consideration throughout the project design to ensure efficient and scalable implementations.


---

## 🖼️ Example Filters

| Filter Type     | Matrix         | Effect                                  |
|------------------|----------------|-----------------------------------------|
| Smoothing        | `H_av1`, `H_av2` | Noise reduction and blur                |
| Sharpening       | `H_sh1`         | Enhanced contrast and edges             |
| Edge Detection   | `H_ed1`, `H_ed2` | Gradient and Laplacian-based edge maps  |

---

## 🧠 Highlights

- Implementation of **matrix convolution** from first principles  
- Clear separation between **mathematical model** and **efficient numerical computation**  
- Exploration of **algorithmic complexity** and **hardware performance**  
- Designed for **clarity, correctness, and reproducibility**

---

## 🧩 Repository Structure

The repository follows a compact, reproducible structure:

    .
    ├── Source/           # Source code (C++ / Eigen)
    ├── Pictures/         # Sample input images and generated filtered images
    ├── Matrices/         # Predefined and generated matrices used in the project, including convolution kernels and intermediate data
    └── README.md         # Project documentation

---

## 👥 Authors

Developed by Francesco Calzona, Aldas Lenkšas and Alessandro Masini

---

## 📚 Keywords

`Image Processing` · `Matrix Convolution` · `Linear Algebra` · `Eigen` · `C++` · `Performance Optimization`
