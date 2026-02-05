#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <deque>
#include <vector>
#include <algorithm>
#include <cctype>
#include <thread>
#include <chrono>

using namespace std;

// -------------------- Utilidades --------------------
static inline string trim(const string& s) {
    size_t i = 0, j = s.size();
    while (i < j && isspace((unsigned char)s[i])) i++;
    while (j > i && isspace((unsigned char)s[j - 1])) j--;
    return s.substr(i, j - i);
}

static inline bool starts_with(const string& s, const string& p) {
    return s.size() >= p.size() && equal(p.begin(), p.end(), s.begin());
}

static vector<string> split_ws(const string& s) {
    vector<string> out;
    istringstream iss(s);
    string tok;
    while (iss >> tok) out.push_back(tok);
    return out;
}

static unordered_set<string> parse_state_list(const string& rhs) {
    unordered_set<string> st;
    string s = rhs;
    for (char& c : s) if (c == ',') c = ' ';
    istringstream iss(s);
    string x;
    while (iss >> x) st.insert(x);
    return st;
}

static unordered_set<char> parse_char_alphabet(const string& rhs) {
    unordered_set<char> a;
    istringstream iss(rhs);
    string tok;
    while (iss >> tok) {
        if (tok.size() != 1) {
            throw runtime_error("Cada simbolo en tape_alphabet debe ser 1 caracter: '" + tok + "'");
        }
        a.insert(tok[0]);
    }
    return a;
}

static void clear_console() {
#ifdef _WIN32
    system("cls");
#else
    std::cout << "\x1b[2J\x1b[H";
#endif
}

static void sleep_ms(long long ms) {
    if (ms <= 0) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(ms));
}

//TM
struct Transition {
    string next_state;
    char write_sym;
    char move; // SOLO L o R
};

struct TM {
    char blank = '_';
    string start_state = "q0";

    unordered_set<string> states;        // obligatorio
    unordered_set<string> accept_states; // opcional
    unordered_set<char> tape_alphabet;   // opcional

    unordered_map<string, Transition> delta;

    static string key(const string& st, char read) {
        string k = st;
        k.push_back('\x1F');
        k.push_back(read);
        return k;
    }

    bool has_transition(const string& st, char read) const {
        return delta.find(key(st, read)) != delta.end();
    }

    Transition get_transition(const string& st, char read) const {
        return delta.at(key(st, read));
    }
};

static void validate_state_in_set(const TM& tm, const string& q, const string& fieldName) {
    if (!tm.states.empty() && !tm.states.count(q)) {
        throw runtime_error("El estado '" + q + "' (en " + fieldName + ") NO esta declarado en states:");
    }
}

static void validate_symbol_in_alphabet(const TM& tm, char c, const string& where) {
    if (!tm.tape_alphabet.empty() && !tm.tape_alphabet.count(c)) {
        throw runtime_error(string("El simbolo '") + c + "' usado en " + where + " NO esta en tape_alphabet");
    }
}

/*
  Transición:
    qOrigen (A/B C) qDestino
  donde C ∈ {L, R} (SIN stay)
*/
static void parse_transition_line(const string& line, int lineno, TM& tm) {
    string s = trim(line);
    auto toks = split_ws(s);
    if (toks.size() < 3) {
        throw runtime_error("Transicion invalida (linea " + to_string(lineno) + "): " + line);
    }

    string from = toks[0];

    size_t p1 = s.find('(');
    size_t p2 = s.rfind(')');
    if (p1 == string::npos || p2 == string::npos || p2 < p1) {
        throw runtime_error("Faltan parentesis en transicion (linea " + to_string(lineno) + "): " + line);
    }

    string after = trim(s.substr(p2 + 1));
    auto afterToks = split_ws(after);
    if (afterToks.size() != 1) {
        throw runtime_error("Debe haber exactamente 1 estado destino despues de ')'(linea " + to_string(lineno) + "): " + line);
    }
    string to = afterToks[0];

    string inside = trim(s.substr(p1 + 1, p2 - p1 - 1)); // "A/B C"
    auto insideToks = split_ws(inside);
    if (insideToks.size() != 2) {
        throw runtime_error("Dentro de ( ) debe venir 'A/B C' (linea " + to_string(lineno) + "): " + line);
    }

    string ab = insideToks[0];
    string mvS = insideToks[1];

    size_t slash = ab.find('/');
    if (slash == string::npos) {
        throw runtime_error("Se esperaba A/B dentro de ( ) (linea " + to_string(lineno) + "): " + line);
    }

    string aS = ab.substr(0, slash);
    string bS = ab.substr(slash + 1);

    if (aS.size() != 1 || bS.size() != 1 || mvS.size() != 1) {
        throw runtime_error("A, B y C deben ser 1 caracter cada uno (linea " + to_string(lineno) + "): " + line);
    }

    char read  = aS[0];
    char write = bS[0];
    char mv    = mvS[0];

    if (mv != 'L' && mv != 'R') {
        throw runtime_error("Movimiento invalido '" + string(1, mv) + "'. Solo se permite L o R (sin stay). Linea " + to_string(lineno));
    }

    validate_state_in_set(tm, from, "transitions");
    validate_state_in_set(tm, to, "transitions");
    validate_symbol_in_alphabet(tm, read, "lectura");
    validate_symbol_in_alphabet(tm, write, "escritura");

    string k = TM::key(from, read);
    if (tm.delta.find(k) != tm.delta.end()) {
        throw runtime_error("Transicion duplicada para (" + from + "," + string(1, read) + ") en linea " + to_string(lineno));
    }

    tm.delta[k] = Transition{to, write, mv};
}

static TM load_tm(const string& path) {
    ifstream fin(path);
    if (!fin) throw runtime_error("No se pudo abrir el archivo de maquina: " + path);

    TM tm;
    string line;
    bool in_transitions = false;
    int lineno = 0;

    while (getline(fin, line)) {
        lineno++;

        auto pos_hash = line.find('#');
        if (pos_hash != string::npos) line = line.substr(0, pos_hash);
        line = trim(line);
        if (line.empty()) continue;

        if (!in_transitions) {
            if (starts_with(line, "transitions:")) {
                in_transitions = true;
                continue;
            }

            auto pos_colon = line.find(':');
            if (pos_colon == string::npos) {
                throw runtime_error("Linea invalida (falta ':') en " + to_string(lineno) + ": " + line);
            }

            string key = trim(line.substr(0, pos_colon));
            string rhs = trim(line.substr(pos_colon + 1));

            if (key == "blank") {
                if (rhs.size() != 1) throw runtime_error("blank debe ser 1 caracter (linea " + to_string(lineno) + ")");
                tm.blank = rhs[0];
            } else if (key == "start_state") {
                if (rhs.empty()) throw runtime_error("start_state vacio (linea " + to_string(lineno) + ")");
                tm.start_state = rhs;
            } else if (key == "states") {
                if (rhs.empty()) throw runtime_error("states no puede ser vacio (linea " + to_string(lineno) + ")");
                tm.states = parse_state_list(rhs);
            } else if (key == "accept_states") {
                if (!rhs.empty()) tm.accept_states = parse_state_list(rhs);
            } else if (key == "tape_alphabet") {
                if (!rhs.empty()) tm.tape_alphabet = parse_char_alphabet(rhs);
            } else {
                // se ignoran otras claves
            }
        } else {
            parse_transition_line(line, lineno, tm);
        }
    }

    if (tm.states.empty()) {
        throw runtime_error("Debes declarar 'states:' con todos los estados (requisito del formato).");
    }

    validate_state_in_set(tm, tm.start_state, "start_state");
    for (const auto& q : tm.accept_states) validate_state_in_set(tm, q, "accept_states");

    if (!tm.tape_alphabet.empty() && !tm.tape_alphabet.count(tm.blank)) {
        throw runtime_error("El simbolo blank '" + string(1, tm.blank) + "' debe estar en tape_alphabet");
    }

    return tm;
}

// Cinta
struct Tape {
    deque<char> cells;
    long long left_pos = 0;
    long long head_pos = 0;
    char blank = '_';

    long long idx() const { return head_pos - left_pos; }

    void ensure_head_cell() {
        long long i = idx();
        if (cells.empty()) {
            cells.push_back(blank);
            left_pos = head_pos;
            return;
        }
        while (i < 0) { cells.push_front(blank); left_pos--; i++; }
        while (i >= (long long)cells.size()) { cells.push_back(blank); }
    }

    char read() { ensure_head_cell(); return cells[(size_t)idx()]; }
    void write(char c) { ensure_head_cell(); cells[(size_t)idx()] = c; }

    void move(char mv) {
        if (mv == 'L') head_pos--;
        else if (mv == 'R') head_pos++;
    }

    string useful_content() const {
        if (cells.empty()) return "";
        long long n = (long long)cells.size();
        long long i = 0;
        while (i < n && cells[(size_t)i] == blank) i++;
        long long j = n - 1;
        while (j >= 0 && cells[(size_t)j] == blank) j--;
        if (i > j) return "";
        string out;
        out.reserve((size_t)(j - i + 1));
        for (long long k = i; k <= j; k++) out.push_back(cells[(size_t)k]);
        return out;
    }
};

struct ViewWindow {
    string view;
    long long a_index = 0; //indice del cabezal
};

static ViewWindow make_view_window(Tape& t, int max_width = 120, int margin = 20) {
    t.ensure_head_cell();

    long long n = (long long)t.cells.size();
    long long head_i = t.head_pos - t.left_pos;

    if (n <= 0) {
        t.cells.push_back(t.blank);
        t.left_pos = t.head_pos;
        n = 1;
        head_i = 0;
    }

    long long first_nb = 0, last_nb = n - 1;
    while (first_nb < n && t.cells[(size_t)first_nb] == t.blank) first_nb++;
    while (last_nb >= 0 && t.cells[(size_t)last_nb] == t.blank) last_nb--;

    if (first_nb > last_nb) {
        first_nb = max(0LL, head_i);
        last_nb  = min(n - 1, head_i);
    }

    long long a = min(first_nb, max(0LL, head_i - margin));
    long long b = max(last_nb,  min(n - 1, head_i + margin));

    long long width = b - a + 1;
    if (width > max_width) {
        long long half = max_width / 2;
        a = max(0LL, head_i - half);
        b = min(n - 1, a + max_width - 1);
        a = max(0LL, a);
        b = min(n - 1, b);
        if (b - a + 1 > max_width) {
            b = a + max_width - 1;
            if (b > n - 1) { b = n - 1; a = max(0LL, b - (max_width - 1)); }
        }
    }

    string s;
    s.reserve((size_t)(b - a + 1));
    for (long long i = a; i <= b; i++) s.push_back(t.cells[(size_t)i]);

    return {s, a};
}

static string head_marker_line(Tape& t, const ViewWindow& w) {
    t.ensure_head_cell();
    long long head_i = t.head_pos - t.left_pos;
    long long pos_in_view = head_i - w.a_index;

    string m(w.view.size(), ' ');
    if (pos_in_view >= 0 && pos_in_view < (long long)m.size()) {
        m[(size_t)pos_in_view] = '^';
    } else {
        if (!m.empty()) m.back() = '^';
    }
    return m;
}

// Simulación
enum class HaltReason { ACCEPT, NO_TRANSITION, MAX_STEPS };

struct RunResult {
    HaltReason reason;
    string final_state;
    long long steps;
    string final_tape_useful;
};

static RunResult simulate(
    const TM& tm,
    const string& input,
    long long max_steps,
    bool trace,
    bool animate,
    long long delay_ms
) {
    Tape tape;
    tape.blank = tm.blank;

    tape.cells.clear();
    tape.left_pos = 0;
    tape.head_pos = 0;

    if (input.empty()) tape.cells.push_back(tm.blank);
    else for (char c : input) tape.cells.push_back(c);

    string state = tm.start_state;
    long long step = 0;

    auto make_res = [&](HaltReason r, const string& st, long long steps) -> RunResult {
        tape.ensure_head_cell();
        return {r, st, steps, tape.useful_content()};
    };

    bool first_frame = true;

    auto print_step = [&](const string& info_line) {
        if (animate && !first_frame) clear_console();
        first_frame = false;

        ViewWindow w = make_view_window(tape);
        string m = head_marker_line(tape, w);

        cout << "Paso " << step << " | Estado: " << state
             << " | Cabezal(pos): " << tape.head_pos << "\n";
        cout << "Cinta:   " << w.view << "\n";
        cout << "         " << m << "\n";
        cout << info_line << "\n";
        cout << "------------------------------------------------------------\n";
        cout.flush();

        if (animate) sleep_ms(delay_ms);
    };

    if (trace) {
        if (animate) clear_console();
        print_step("Inicio (sin transicion aplicada).");
    }

    for (; step < max_steps; step++) {
        if (!tm.accept_states.empty() && tm.accept_states.count(state)) {
            if (trace) {
                bool saved_animate = animate;
                animate = false;
                print_step("Detenido: estado de aceptacion alcanzado.");
                animate = saved_animate;
            }
            return make_res(HaltReason::ACCEPT, state, step);
        }

        char read = tape.read();
        if (!tm.has_transition(state, read)) {
            if (trace) {
                bool saved_animate = animate;
                animate = false;
                ostringstream oss;
                oss << "Detenido: NO hay transicion para (" << state << "," << read << ").";
                print_step(oss.str());
                animate = saved_animate;
            }
            return make_res(HaltReason::NO_TRANSITION, state, step);
        }

        Transition tr = tm.get_transition(state, read);

        long long old_head = tape.head_pos;
        char old_sym = read;
        string old_state = state;

        tape.write(tr.write_sym);
        tape.move(tr.move);
        state = tr.next_state;

        if (trace) {
            ostringstream oss;
            oss << "Transicion: " << old_state << " (" << old_sym << "/" << tr.write_sym
                << " " << tr.move << ") " << tr.next_state
                << " | Movio cabezal: " << old_head << " -> " << tape.head_pos;
            step++;
            print_step(oss.str());
            step--;
        }
    }

    if (trace) {
        bool saved_animate = animate;
        animate = false;
        print_step("Detenido: max_steps alcanzado.");
        animate = saved_animate;
    }
    return make_res(HaltReason::MAX_STEPS, state, max_steps);
}

static string read_file_all(const string& path) {
    ifstream fin(path);
    if (!fin) throw runtime_error("No se pudo abrir archivo: " + path);
    ostringstream oss;
    oss << fin.rdbuf();
    string s = oss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

static void usage(const char* prog) {
    cerr << "Uso:\n"
         << "  " << prog << " <machine.txt> [input]\n"
         << "  " << prog << " <machine.txt> --input-file <cadena.txt>\n"
         << "Opciones:\n"
         << "  --max-steps N        (default 100000)\n"
         << "  --no-trace           (no imprimir cada paso)\n"
         << "  --delay-ms N         (default 250) tiempo entre frames\n"
         << "  --no-animate         (no limpia la consola; imprime normal)\n"
         << "  --halt-is-accept     (cuando no hay transicion: ACEPTA)\n"
         << "  --halt-is-reject     (cuando no hay transicion: RECHAZA)\n";
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) { usage(argv[0]); return 1; }

        string machine_path = argv[1];
        string input, input_file;
        long long max_steps = 100000;
        bool trace = true;

        // Animación
        bool animate = true;
        long long delay_ms = 250;

        enum class HaltPolicy { AUTO, ACCEPT, REJECT };
        HaltPolicy halt_policy = HaltPolicy::AUTO;

        for (int i = 2; i < argc; i++) {
            string a = argv[i];
            if (a == "--input-file" && i + 1 < argc) input_file = argv[++i];
            else if (a == "--max-steps" && i + 1 < argc) max_steps = stoll(argv[++i]);
            else if (a == "--no-trace") trace = false;
            else if (a == "--delay-ms" && i + 1 < argc) delay_ms = stoll(argv[++i]);
            else if (a == "--no-animate") animate = false;
            else if (a == "--halt-is-accept") halt_policy = HaltPolicy::ACCEPT;
            else if (a == "--halt-is-reject") halt_policy = HaltPolicy::REJECT;
            else if (a.rfind("--", 0) == 0) throw runtime_error("Opcion desconocida: " + a);
            else {
                if (input.empty()) input = a;
                else input += a;
            }
        }

        TM tm = load_tm(machine_path);

        if (!input_file.empty()) input = read_file_all(input_file);
        if (input.empty()) {
            cout << "Ingresa la cadena de entrada (una linea). Vacio = epsilon:\n> ";
            getline(cin, input);
        }

        bool halt_is_accept = false;
        if (halt_policy == HaltPolicy::ACCEPT) halt_is_accept = true;
        else if (halt_policy == HaltPolicy::REJECT) halt_is_accept = false;
        else halt_is_accept = tm.accept_states.empty();

        cout << "=== Simulacion de MT (paro por no transicion) ===\n";
        cout << "Archivo maquina: " << machine_path << "\n";
        cout << "Entrada: \"" << input << "\"\n";
        cout << "Blank: '" << tm.blank << "' | Start: " << tm.start_state << "\n";
        cout << "Tiene estados de aceptacion: " << (tm.accept_states.empty() ? "NO" : "SI") << "\n";
        cout << "------------------------------------------------------------\n\n";

        RunResult res = simulate(tm, input, max_steps, trace, animate && trace, delay_ms);

        cout << "\n=== Resultado ===\n";
        cout << "Estado final: " << res.final_state << "\n";
        cout << "Pasos ejecutados: " << res.steps << "\n";
        cout << "Cinta final (util): " << (res.final_tape_useful.empty() ? "(vacia)" : "\"" + res.final_tape_useful + "\"") << "\n";

        // if (res.reason == HaltReason::ACCEPT) {
        //     cout << "Resultado: ACEPTADA (estado de aceptacion alcanzado).\n";
        // } else if (res.reason == HaltReason::MAX_STEPS) {
        //     cout << "Resultado: HALT forzado (max_steps; posible bucle infinito).\n";
        // } else { // NO_TRANSITION
        //     cout << "La MT se detuvo porque NO hay transicion valida.\n";
        //     cout << "Resultado: " << (halt_is_accept ? "ACEPTADA" : "RECHAZADA") << " (por HALT).\n";
        // }

        return 0;
    } catch (const exception& e) {
        cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}