#include <iostream>
#include <vector>
#include <cmath>
#include <stdexcept>
#include <iomanip>

// Функция для вывода матрицы
void printMatrix(const std::vector<std::vector<double>>& mat)
{
    for (const auto& row : mat)
    {
        for (double val : row)
        {
            std::cout << std::fixed << std::setprecision(4) << val << "\t";
        }

        std::cout << "\n";
    }
}

// Функция для вывода вектора
void printVector(const std::vector<double>& vec)
{
    for (double val : vec)
    {
        std::cout << std::fixed << std::setprecision(4) << val << "\n";
    }
}

// Метод Гаусса с выбором главного элемента по строкам для решения Ax = b
std::vector<double> gaussSolve(std::vector<std::vector<double>> A, std::vector<double> b)
{
    int n = A.size(); // Размер матрицы A

    // Проверка соответствия размера вектора b размеру матрицы A
    if (b.size() != n)
    {
        throw std::invalid_argument("Размер вектора b не соответствует размеру матрицы A!");
    }

    // Присоединение вектора b к матрице A
    for (int i = 0; i < n; ++i)
    {
        A[i].push_back(b[i]);
    }

    // Прямой ход
    for (int i = 0; i < n; ++i)
    {
        // Поиск главного элемента в i-м столбце
        int max_row = i; // Индекс строки с максимальным по модулю элементом
        double max_val = std::abs(A[i][i]); // Абсолютное значение текущего главного элемента

        // Перебираем строки ниже текущей (i+1) для поиска большего главного элемента
        for (int k = i + 1; k < n; ++k)
        {
            if (std::abs(A[k][i]) > max_val)
            {
                max_val = std::abs(A[k][i]); // Обновление максимального значения
                max_row = k; // Обновление индекса строки с главным элементом
            }
        }

        // Проверка матрицы на вырожденность
        if (max_val < 1e-14)
        {
            throw std::runtime_error("Матрица вырождена!");
        }

        // Перестановка строк для выбора главного элемента
        if (max_row != i)
        {
            std::swap(A[i], A[max_row]);
        }

        // Приведение к верхнетреугольному виду
        for (int k = i + 1; k < n; ++k)
        {
            double factor = A[k][i] / A[i][i];

            // Обнуление элементов под главным элементом
            for (int j = i; j < n + 1; ++j)
            {
                A[k][j] -= factor * A[i][j];
            }
        }
    }

    // Обратный ход
    std::vector<double> x(n);

    for (int i = n - 1; i >= 0; --i)
    {
        x[i] = A[i][n]; // b[i] находится в последнем столбце

        for (int j = i + 1; j < n; ++j)
        {
            x[i] -= A[i][j] * x[j];
        }

        x[i] /= A[i][i];
    }

    return x;
}

// Функция для нахождения обратной матрицы методом Гаусса с выбором главного элемента по строкам
std::vector<std::vector<double>> invertMatrix(const std::vector<std::vector<double>>& inputA)
{
    int n = inputA.size(); // Размер вектора

    // Проверка на вид матрицы
    for (const auto& row : inputA)
    {
        if ((int)row.size() != n)
        {
            throw std::invalid_argument("Матрица должна быть квадратной!");
        }
    }

    // Создание расширенной матрицы [A | E], где E - единичная матрица
    std::vector<std::vector<double>> augmentedMatrix(n, std::vector<double>(2 * n, 0.0));

    // Копирование исходной матрицы
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            augmentedMatrix[i][j] = inputA[i][j];
        }

        augmentedMatrix[i][n + i] = 1.0; // Единичная матрица
    }

    // Прямой ход
    for (int i = 0; i < n; ++i)
    {
        // Поиск главного элемента в i-м столбце
        int max_row = i;
        double max_val = std::abs(augmentedMatrix[i][i]);

        for (int k = i + 1; k < n; ++k)
        {
            if (std::abs(augmentedMatrix[k][i]) > max_val)
            {
                max_val = std::abs(augmentedMatrix[k][i]);
                max_row = k;
            }
        }

        // Проверка матрицы на вырожденность
        if (max_val < 1e-14)
        {
            throw std::runtime_error("Матрица вырождена, обратной матрицы не существует!");
        }

        // Перестановка строк для выбора главного элемента
        if (max_row != i)
        {
            std::swap(augmentedMatrix[i], augmentedMatrix[max_row]);
        }

        double diag = augmentedMatrix[i][i]; // Нормализация строки i

        for (int j = 0; j < 2 * n; ++j)
        {
            augmentedMatrix[i][j] /= diag;
        }

        // Обнуление элементов над и под главным элементом
        for (int k = 0; k < n; ++k)
        {
            if (k == i)
            {
                continue;
            }

            double factor = augmentedMatrix[k][i];

            // Обнуление элементов
            for (int j = 0; j < 2 * n; ++j)
            {
                augmentedMatrix[k][j] -= factor * augmentedMatrix[i][j];
            }
        }
    }

    // Извлечение обратной матрицы (правая часть расширенной матрицы)
    std::vector<std::vector<double>> invA(n, std::vector<double>(n));

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            invA[i][j] = augmentedMatrix[i][n + j];
        }
    }

    return invA;
}

int main()
{
    setlocale(LC_ALL, "Russian");

    int n = 0; // Размер матрицы

    std::cout << "Введите размер матрицы n: ";

    // Проверка ввода
    if (!(std::cin >> n) || n <= 0)
    {
        std::cerr << "Некорректный размер!\n";
        return 1;
    }

    std::vector<std::vector<double>> A(n, std::vector<double>(n)); // Создание матрицы A
    std::vector<double> b(n); // Создание вектора b

    std::cout << "Введите матрицу A (" << n << "x" << n << "):\n";

    // Считывание элементов матрицы A
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            if (!(std::cin >> A[i][j]))
            {
                std::cerr << "Ошибка ввода матрицы!\n";
                return 1;
            }
        }
    }

    std::cout << "Введите вектор b (" << n << " элементов):\n";

    // Считывание элементов вектора b
    for (int i = 0; i < n; ++i)
    {
        if (!(std::cin >> b[i]))
        {
            std::cerr << "Ошибка ввода вектора b\n";
            return 1;
        }
    }

    // Обработка исключений
    try
    {
        // Решение системы линейных уравнений Ax = b
        std::vector<double> x = gaussSolve(A, b);
        std::cout << "Решение системы Ax = b:\n";
        printVector(x);

        // Нахождение обратной матрицы к матрице A
        std::vector<std::vector<double>> invA = invertMatrix(A);
        std::cout << "Обратная матрица к A:\n";
        printMatrix(invA);
    }
    catch (const std::exception& ex)
    {
        std::cerr << "Ошибка: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
