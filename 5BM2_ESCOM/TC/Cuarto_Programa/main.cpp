#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <stack>
#include <map>
#include <algorithm>

using namespace std;

struct Transition {
    string nextState;
    string push;
};

map< tuple<string,string,string>, Transition > delta;

vector<string> states;
vector<string> inputAlphabet;
vector<string> stackAlphabet;
string initialState;
string initialStack;
vector<string> acceptingStates;

ofstream logFile;   // archivo donde guardaremos el trazado
vector<string> timeline; // para generar la "gráfica"

// ======================================================================
// Utilidades
// ======================================================================
vector<string> split(const string &s, char delim) {
    vector<string> result;
    string item;
    stringstream ss(s);
    while(getline(ss, item, delim)) {
        if(!item.empty())
            result.push_back(item);
    }
    return result;
}

string trim(const string &s) {
    string r = s;
    r.erase(remove(r.begin(), r.end(), ' '), r.end());
    return r;
}

bool isAccepting(const string &q) {
    return find(acceptingStates.begin(), acceptingStates.end(), q) != acceptingStates.end();
}

string stackToString(stack<string> st) {
    vector<string> v;
    while(!st.empty()) {
        v.push_back(st.top());
        st.pop();
    }
    reverse(v.begin(), v.end());
    string s = "";
    for (auto &x : v) s += x;
    return s;
}

// ======================================================================
// Simulación con trazado y timeline
// ======================================================================
bool simulateDPDA(const string &input) {
    string currentState = initialState;
    stack<string> st;

    for(int i = initialStack.size() - 1; i >= 0; --i)
        st.push(string(1, initialStack[i]));

    logFile << "===== INICIO DE SIMULACION =====\n\n";

    int pos = 0;
    int n = input.size();

    while(true) {
        string remaining = (pos < n ? input.substr(pos) : "ε");
        string a = (pos < n ? string(1, input[pos]) : "ε");
        string top = st.empty() ? "EMPTY" : st.top();
        string pilaStr = stackToString(st);

        // Guardar en timeline
        timeline.push_back(
            "Estado: " + currentState +
            " | Entrada: " + a +
            " | Pila: " + pilaStr
        );

        // Guardar trazado en archivo
        logFile << "---------------------------------------------\n";
        logFile << "Estado actual: " << currentState << "\n";
        logFile << "Entrada actual: " << a << " (restante: " << remaining << ")\n";
        logFile << "Tope de pila: " << top << "\n";
        logFile << "Pila completa: " << pilaStr << "\n";

        auto key = make_tuple(currentState, a, top);

        if(delta.count(key)) {
            Transition t = delta[key];

            logFile << "Transicion aplicada: ("
                    << currentState << "," << a << "," << top
                    << ") -> (" << t.nextState << "," << t.push << ")\n";

            if(a != "ε") pos++;

            st.pop();
            if(t.push != "ε") {
                for(int i = t.push.size()-1; i >= 0; --i)
                    st.push(string(1, t.push[i]));
            }

            currentState = t.nextState;
        }
        else {
            // Intentar transición epsilon
            auto key2 = make_tuple(currentState, "ε", top);
            if(delta.count(key2)) {
                Transition t = delta[key2];

                logFile << "Transicion epsilon aplicada: ("
                        << currentState << ",ε," << top
                        << ") -> (" << t.nextState << "," << t.push << ")\n";

                st.pop();
                if(t.push != "ε") {
                    for(int i = t.push.size()-1; i >= 0; --i)
                        st.push(string(1, t.push[i]));
                }

                currentState = t.nextState;
            }
            else {
                logFile << "No hay transicion aplicable.\n";
                break;
            }
        }
    }

    bool accepted = (pos == n && isAccepting(currentState));

    logFile << "\nCadena procesada: " << input << "\n";
    logFile << "Resultado: " << (accepted ? "ACEPTADA" : "RECHAZADA") << "\n";

    return accepted;
}

// ======================================================================
// Lectura del PDA
// ======================================================================
void loadPDA(const string &filename) {
    ifstream file(filename);
    if(!file) {
        cout << "Error al abrir archivo del PDA\n";
        exit(1);
    }

    string line;
    while(getline(file, line)) {
        if(line.empty()) continue;

        if(line.find("states:") == 0) {
            states = split(trim(line.substr(7)), ',');
        }
        else if(line.find("input:") == 0) {
            inputAlphabet = split(trim(line.substr(6)), ',');
        }
        else if(line.find("stack:") == 0) {
            stackAlphabet = split(trim(line.substr(6)), ',');
        }
        else if(line.find("initial_state:") == 0) {
            initialState = trim(line.substr(14));
        }
        else if(line.find("initial_stack:") == 0) {
            initialStack = trim(line.substr(14));
        }
        else if(line.find("accepting:") == 0) {
            acceptingStates = split(trim(line.substr(10)), ',');
        }
        else if(line.find("(") == 0) {
            string s = trim(line);
            size_t arrow = s.find("->");

            string lhs = s.substr(0, arrow);
            string rhs = s.substr(arrow + 2);

            lhs = lhs.substr(1, lhs.size() - 2);
            rhs = rhs.substr(1, rhs.size() - 2);

            auto L = split(lhs, ',');
            auto R = split(rhs, ',');

            string q = L[0];
            string a = L[1];
            string X = L[2];

            string q2 = R[0];
            string gamma = R[1];

            delta[ make_tuple(q, a, X) ] = { q2, gamma };
        }
    }
}

// ======================================================================
// MAIN
// ======================================================================
int main() {
    string pdaFile = "anbncm.txt";
    string inputFile = "anbncmcadena2.txt";

    logFile.open("pda_trazado.log");

    loadPDA(pdaFile);

    ifstream in(inputFile);
    string cadena;
    in >> cadena;

    bool accepted = simulateDPDA(cadena);
    logFile.close();

    // Mostrar gráfica ASCII
    cout << "\n======= GRAFICA ASCII DEL RECORRIDO =======\n\n";
    for (int i = 0; i < timeline.size(); i++) {
        cout << i << ": " << timeline[i] << "\n";
    }

    cout << "\nResultado final: " << (accepted ? "ACEPTADA" : "RECHAZADA") << "\n";

    return 0;
}
