#include <math.h>
#include "../include/functions.h"

double act(double x) {
    return tanh(x);
}

double act_der(double x) {
    return 1 - x * x;
}

double loss(double ypred, double y) {
    return pow(ypred - y, 2) / 2;
}

double loss_der(double ypred, double y) {
    return ypred - y;
}


