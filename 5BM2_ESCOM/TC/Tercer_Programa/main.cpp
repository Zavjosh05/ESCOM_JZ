#include <iostream>
#include <fstream>
#include <string>
#include <cctype>
#include <random>
#include <iomanip>
#include <vector>

using namespace std;

bool esVocal(char ch) {
    char c = tolower(static_cast<unsigned char>(ch));
    return (c=='a'||c=='e'||c=='i'||c=='o'||c=='u');
}

bool esLetra(char ch) {
    return isalpha(static_cast<unsigned char>(ch));
}

string convertirACyV(const string &texto) {
    string patron;
    for (char ch : texto)
        if (esLetra(ch)) patron.push_back(esVocal(ch)?'v':'c');
    return patron;
}

// barras ASCII (versión original)
void dibujarBarra(const string &label, double p_original, double p_generado) {
    const int anchoMax = 50;
    int len_orig = p_original * anchoMax;
    int len_gen = p_generado * anchoMax;

    cout << label << " original: " << fixed << setprecision(4)
         << p_original << " ";
    for(int i=0;i<len_orig;i++) cout << "|";
    cout << "\n";

    cout << label << " generado: " << fixed << setprecision(4)
         << p_generado << " ";
    for(int i=0;i<len_gen;i++) cout << "|";
    cout << "\n\n";
}

int main() {

    cout << "=== PROGRAMA MARKOV CON GRAFICA ASCII (10 COLUMNAS) ===\n\n";

    string nombreArchivo;
    cout << "Nombre del archivo de entrada: ";
    getline(cin, nombreArchivo);

    ifstream archivo(nombreArchivo);
    if(!archivo.is_open()){
        cerr << "Error: no se pudo abrir el archivo.\n";
        return 1;
    }

    string texto, linea;
    while(getline(archivo,linea)) texto += linea + '\n';

    string patron = convertirACyV(texto);
    int total = patron.size();

    if(total == 0){
        cout << "No hay letras válidas.\n";
        return 1;
    }

    // ESTADÍSTICAS ORIGINALES

    int countC=0, countV=0;
    for(char ch : patron)
        (ch=='c') ? countC++ : countV++;

    double pC = (double)countC / total;
    double pV = (double)countV / total;

    cout << "\n========= ESTADÍSTICAS ORIGINALES =========\n";
    cout << "Total de letras procesadas: " << total << "\n";
    cout << "Consonantes: " << countC << " (" << pC << ")\n";
    cout << "Vocales:     " << countV << " (" << pV << ")\n\n";

    // MATRIZ DE TRANSICIÓN

    int cc=0,cv=0,vc=0,vv=0;
    for(int i=0;i+1<total;i++){
        char a=patron[i], b=patron[i+1];
        if(a=='c'&&b=='c') cc++;
        else if(a=='c'&&b=='v') cv++;
        else if(a=='v'&&b=='c') vc++;
        else vv++;
    }

    int desdeC = cc+cv;
    int desdeV = vc+vv;

    double p_cc = (desdeC ? (double)cc/desdeC : pC);
    double p_cv = (desdeC ? (double)cv/desdeC : pV);
    double p_vc = (desdeV ? (double)vc/desdeV : pC);
    double p_vv = (desdeV ? (double)vv/desdeV : pV);

    cout << "========= MATRIZ DE TRANSICION =========\n";
    cout << "Desde c -> c: " << p_cc << "\n";
    cout << "Desde c -> v: " << p_cv << "\n";
    cout << "Desde v -> c: " << p_vc << "\n";
    cout << "Desde v -> v: " << p_vv << "\n\n";

    // GENERAR TEXTO MARKOV

    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution<double> dist(0.0,1.0);

    char estado = (dist(gen)<pC?'c':'v');

    string generado;
    generado.reserve(total);
    generado.push_back(estado);

    int acumC = (estado=='c'?1:0);
    int acumV = (estado=='v'?1:0);

    vector<double> histC(total), histV(total);
    histC[0] = (double)acumC/1;
    histV[0] = (double)acumV/1;

    for(int i=1;i<total;i++){

        double r = dist(gen);

        if(estado=='c') estado = (r<p_cc?'c':'v');
        else estado = (r<p_vc?'c':'v');

        generado.push_back(estado);

        if(estado=='c') acumC++; else acumV++;

        histC[i] = (double)acumC/(i+1);
        histV[i] = (double)acumV/(i+1);
    }

    double pC_gen = (double)acumC / total;
    double pV_gen = (double)acumV / total;

    cout << "========= ESTADISTICAS DEL TEXTO GENERADO =========\n";
    cout << "P(c) generado = " << pC_gen << "\n";
    cout << "P(v) generado = " << pV_gen << "\n\n";

    // COMPARACIÓN BARRAS ASCII

    cout << "========= COMPARACION PROBABILIDADES =========\n\n";
    dibujarBarra("Consonantes (c)", pC, pC_gen);
    dibujarBarra("Vocales      (v)", pV, pV_gen);

    cout << "========= GRAFICA ASCII (Para lo generado) =========\n\n";

    const int ALTURA = 20;
    const int COLS = 10;
    const int COLW = 4;

    vector<int> idx(COLS+1);
    for(int i=0;i<=COLS;i++)
        idx[i] = (int)((double)i/COLS * (total-1));

    for(int nivel = ALTURA; nivel>=0; nivel--){
        double umbral = (double)nivel/ALTURA;

        cout << setw(4) << fixed << setprecision(2) << umbral << " | ";

        for(int c=0;c<=COLS;c++){
            int x = idx[c];

            bool upC = (histC[x] >= umbral);
            bool upV = (histV[x] >= umbral);

            char simbolo;
            if(upC && !upV) simbolo='C';
            else if(!upC && upV) simbolo='V';
            else if(upC && upV) simbolo='*';
            else simbolo='.';

            cout << setw(COLW) << simbolo;
        }
        cout << "\n";
    }

    cout << "      ";
    for(int i=0;i<=COLS;i++){
        string label = to_string(i*10) + "% ";
        cout << setw(COLW) << label;
    }

    cout << "\n\n";

    // Leyenda de la tabla

    cout << "Leyenda:\n";
    cout << " C = probabilidad de consonantes >= nivel\n";
    cout << " V = probabilidad de vocales      >= nivel\n";
    cout << " * = ambas >= nivel\n";
    cout << " . = ninguna >= nivel\n\n";

    cout << "========= COMPARACION VISUAL =========\n\n";

    int numero_a_mostrar = 200;
    int mostrar = min(numero_a_mostrar, total);

    cout << "Primeros " << numero_a_mostrar << " caracteres\n\n";
    cout << "Original:  " << patron.substr(0,mostrar) << "\n\n";
    cout << "Generado:  " << generado.substr(0,mostrar) << "\n\n";
    cout << "Diferencias:\n";

    for(int i=0;i<mostrar;i++)
        cout << (patron[i]==generado[i] ? '.' : 'X');

    cout << "\n";

    return 0;
}
