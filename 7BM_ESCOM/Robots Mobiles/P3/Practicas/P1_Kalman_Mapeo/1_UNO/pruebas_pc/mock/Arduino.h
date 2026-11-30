// Arduino.h simulado para compilar Robot_Mapeo en la PC (g++) y probar su logica:
// reloj controlado, Serial con entrada/salida en memoria, pulseIn con distancias
// configurables por pin ECHO. No simula motores (solo guarda el ultimo PWM).
#ifndef ARDUINO_MOCK_H
#define ARDUINO_MOCK_H

#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <string>

#define HIGH 1
#define LOW 0
#define INPUT 0
#define OUTPUT 1
#define F(x) (x)

template <class T, class A, class B> T constrain(T x, A a, B b) { return x < (T)a ? (T)a : (x > (T)b ? (T)b : x); }
template <class A, class B> auto min(A a, B b) -> decltype(a + b) { return a < b ? a : b; }
template <class A, class B> auto max(A a, B b) -> decltype(a + b) { return a > b ? a : b; }

// ---- reloj y pines
extern unsigned long g_us;                 // reloj en microsegundos
extern float g_distancia_cm[14];           // distancia que "ve" cada pin ECHO (<= 0: sin eco)
extern int g_pwm[14], g_dig[14];
inline unsigned long millis() { return g_us / 1000; }
inline unsigned long micros() { return g_us; }
inline void delay(unsigned long ms) { g_us += ms * 1000; }
inline void delayMicroseconds(unsigned int us) { g_us += us; }
inline void pinMode(uint8_t, uint8_t) {}
inline void digitalWrite(uint8_t p, uint8_t v) { g_dig[p] = v; }
inline int digitalRead(uint8_t) { return LOW; }
inline void analogWrite(uint8_t p, int v) { g_pwm[p] = v; }
inline unsigned long pulseIn(uint8_t pin, uint8_t, unsigned long timeout) {
  float d = g_distancia_cm[pin];
  unsigned long us = d > 0 ? (unsigned long)(d * 2 / 0.0343f) : 0;
  if (us == 0 || us > timeout) { g_us += timeout; return 0; }
  g_us += us;
  return us;
}

// ---- Serial
class SerialMock {
 public:
  std::string entrada, salida;
  void begin(unsigned long) {}
  int available() { return (int)entrada.size(); }
  int read() {
    if (entrada.empty()) return -1;
    int c = (unsigned char)entrada[0];
    entrada.erase(0, 1);
    return c;
  }
  void print(const char *s) { salida += s; }
  void print(char c) { salida += c; }
  void print(unsigned char v) { num("%u", v); }
  void print(int v) { num("%d", v); }
  void print(unsigned int v) { num("%u", v); }
  void print(long v) { num("%ld", v); }
  void print(unsigned long v) { num("%lu", v); }
  void print(double v, int dec = 2) {
    char b[48];
    snprintf(b, sizeof(b), "%.*f", dec, v);
    salida += b;
  }
  template <class T> void println(T v) { print(v); salida += "\r\n"; }
  void println(double v, int dec) { print(v, dec); salida += "\r\n"; }
  void println() { salida += "\r\n"; }

 private:
  template <class T> void num(const char *f, T v) {
    char b[32];
    snprintf(b, sizeof(b), f, v);
    salida += b;
  }
};
extern SerialMock Serial;

#endif
