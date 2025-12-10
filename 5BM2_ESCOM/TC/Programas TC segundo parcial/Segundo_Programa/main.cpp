#include <opencv2/opencv.hpp>
#include <iostream>
#include <random>

using namespace std;
using namespace cv;

// Distancia euclidiana entre dos colores
float distancia(const Vec3f& a, const Vec3f& b) {
    return sqrt(
        (a[0] - b[0]) * (a[0] - b[0]) +
        (a[1] - b[1]) * (a[1] - b[1]) +
        (a[2] - b[2]) * (a[2] - b[2])
    );
}

// Inicializacion de centroides aleatoriamente desde los píxeles
vector<Vec3f> inicializarCentroides(const Mat& datos, int K) {
    vector<Vec3f> centroides;
    random_device rd;
    mt19937 gen(rd());
    uniform_int_distribution<> distrib(0, datos.rows - 1);

    for (int i = 0; i < K; i++) {
        centroides.push_back(datos.at<Vec3f>(distrib(gen), 0));
    }
    return centroides;
}

void kmeans_manual(const Mat& datos, int K, Mat& labels, vector<Vec3f>& centroides, int maxIter = 10) {

    int N = datos.rows;

    centroides = inicializarCentroides(datos, K);
    labels = Mat(N, 1, CV_32S);

    for (int iter = 0; iter < maxIter; iter++) {
        //Asignacion de cada punto al centroide más cercano
        for (int i = 0; i < N; i++) {
            Vec3f punto = datos.at<Vec3f>(i, 0);

            float mejorDist = FLT_MAX;
            int mejorCluster = 0;

            for (int c = 0; c < K; c++) {
                float d = distancia(punto, centroides[c]);
                if (d < mejorDist) {
                    mejorDist = d;
                    mejorCluster = c;
                }
            }

            labels.at<int>(i, 0) = mejorCluster;
        }

        //Recalculamiento de centroides
        vector<Vec3f> suma(K, Vec3f(0, 0, 0));
        vector<int> cuenta(K, 0);

        for (int i = 0; i < N; i++) {
            int c = labels.at<int>(i, 0);
            suma[c] += datos.at<Vec3f>(i, 0);
            cuenta[c]++;
        }

        for (int c = 0; c < K; c++) {
            if (cuenta[c] > 0) {
                centroides[c] = suma[c] / (float)cuenta[c];
            }
        }

        cout << "Iteracion " << iter + 1 << " completada." << endl;
    }
}


int main(int argc, char** argv) {

    string rutaImagen;

    if (argc > 1) {
        rutaImagen = argv[1];
    } else {
        cout << "Ruta de la imagen: ";
        cin >> rutaImagen;
    }

    int K;
    cout << "Numero de clusters (K): ";
    cin >> K;

    if (K <= 0) {
        cout << "Error: K debe ser mayor a 0." << endl;
        return -1;
    }

    Mat img = imread(rutaImagen);
    if (img.empty()) {
        cout << "Error: No se pudo cargar la imagen." << endl;
        return -1;
    }

    // Convertir a float y vectorizar
    Mat datos;
    img.convertTo(datos, CV_32F);
    datos = datos.reshape(1, img.total());  // N filas, 1 columna (Vec3f)

    Mat labels;
    vector<Vec3f> centroides;

    cout << "Ejecutando K-Means manual..." << endl;

    kmeans_manual(datos, K, labels, centroides, 10);

    // Reconstrucción de imagen
    Mat resultado(img.size(), img.type());
    int idx = 0;

    for (int y = 0; y < img.rows; y++) {
        for (int x = 0; x < img.cols; x++) {
            int cluster_id = labels.at<int>(idx);
            Vec3f color = centroides[cluster_id];
            resultado.at<Vec3b>(y, x) = Vec3b(color[0], color[1], color[2]);
            idx++;
        }
    }

    imshow("Original", img);
    imshow("K-Means Manual", resultado);

    imwrite("kmeans_manual_resultado.png", resultado);
    cout << "Imagen guardada como kmeans_manual_resultado.png" << endl;

    waitKey(0);
    return 0;
}
