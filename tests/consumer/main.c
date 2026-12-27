#include "jepa.h"
#include <stdio.h>
int main(void){printf("jepa %s\n", jepa_version());return jepa_model_load("missing.gguf", 0)!=0;}
