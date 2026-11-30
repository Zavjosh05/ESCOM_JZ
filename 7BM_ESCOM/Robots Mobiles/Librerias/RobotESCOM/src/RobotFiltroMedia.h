// RobotFiltroMedia.h - media movil de las ultimas N lecturas VALIDAS.
//
// Es el "filtro por media" con el que el apunte pide comparar al Kalman
// (inciso A). Las lecturas invalidas no entran a la ventana: la media se
// queda con las ultimas validas.
//
//   FiltroMedia m(5);
//   if (m.agregar(z, valida)) usar(m.valor());
//
// No depende de Arduino.h (se prueba en la PC).
#ifndef ROBOT_FILTRO_MEDIA_H
#define ROBOT_FILTRO_MEDIA_H

#define MEDIA_MAX 10

class FiltroMedia {
 public:
  explicit FiltroMedia(unsigned char n = 5) { ventana(n); }

  void ventana(unsigned char n) {
    n_ = n < 1 ? 1 : (n > MEDIA_MAX ? MEDIA_MAX : n);
    reiniciar();
  }

  void reiniciar() {
    idx_ = 0;
    cant_ = 0;
  }

  // Regresa true si la lectura entro a la ventana.
  bool agregar(float z, bool valida) {
    if (!valida) return false;
    v_[idx_] = z;
    idx_ = (idx_ + 1) % n_;
    if (cant_ < n_) cant_++;
    return true;
  }

  bool lista() const { return cant_ > 0; }
  // Se recalcula cada vez (N <= 10): sin error acumulado de una suma corrida.
  float valor() const {
    if (!cant_) return 0;
    float s = 0;
    for (unsigned char i = 0; i < cant_; i++) s += v_[i];
    return s / cant_;
  }
  unsigned char cantidad() const { return cant_; }
  unsigned char tamano() const { return n_; }

 private:
  float v_[MEDIA_MAX];
  unsigned char n_, idx_, cant_;
};

#endif
