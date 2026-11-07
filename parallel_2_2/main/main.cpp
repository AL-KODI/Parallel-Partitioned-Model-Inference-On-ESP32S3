#include "parallel_model_partition_2.h"
#include "driver/uart.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdio.h>
#include <string.h>
//#include "tensorflow/lite/version.h"
#define UART_PORT UART_NUM_0
constexpr int tensor_arena_size = 100 * 1024;
uint8_t tensor_arena[tensor_arena_size];

tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;
u_int8_t in_array[5408];
u_int8_t label = 0;   
u_int8_t max = 0;   


extern "C" void app_main(void) {
    //Serial.begin(115200);
    uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_PORT, 5408, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);

    

    // Load model
    const tflite::Model* model = tflite::GetModel(parallel_model_partition_2_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION){
       // printf("Model version mismatch!\n");
        return;
    }

    // Resolver (can optimize later)
    tflite::MicroMutableOpResolver<10> resolver;

resolver.AddConv2D();
resolver.AddDepthwiseConv2D();
resolver.AddFullyConnected();
resolver.AddSoftmax();
resolver.AddReshape();
resolver.AddQuantize();
resolver.AddMaxPool2D();
resolver.AddLogistic();
resolver.AddRelu();

    // Create interpreter
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, tensor_arena_size
    );
    interpreter = &static_interpreter;

    // Allocate memory
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        //printf("Model size: %d\n", serial_model_partition_2_tflite_len);
        //printf("AllocateTensors() failed\n");
        //printf("Arena size: %d\n", tensor_arena_size);
        //printf("Free heap: %ld\n", esp_get_free_heap_size());
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    //printf("Model loaded!\n");


         while(1) {
            int len = uart_read_bytes(UART_PORT, in_array, 5408, 1000 / portTICK_PERIOD_MS);
            if (len > 0)
            {
                //printf("Bytes Received -> %d\n", len);
                  
               /* for (int i = 0; i < 784; i++) {
                     input->data.int8[i] = (int8_t)((int)in_array[i] - 128);
                }*/
                memcpy(input->data.int8, in_array, input->bytes);

                
                  if (interpreter->Invoke() != kTfLiteOk) {
                      //printf("Invoke failed!\n");
                      return;
                  }

                  
                  
                     uart_write_bytes(
                        UART_PORT,
                        (const char *)output->data.int8,
                        output->bytes
                    );
                
                //printf("\n");
                  vTaskDelay(10/portTICK_PERIOD_MS);
                  
                
            }

        }   
}

