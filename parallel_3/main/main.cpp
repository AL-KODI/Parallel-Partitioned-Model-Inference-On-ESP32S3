#include "parallel_model_partition_3.h"
#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdio.h>
#include <string.h>
//#include "tensorflow/lite/version.h"
#define UART_PORT UART_NUM_0
constexpr size_t tensor_arena_size = 300 * 1024;
uint8_t* tensor_arena = nullptr;


tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;
u_int8_t in_array[1600];
u_int8_t label = 0;   
u_int8_t max = 0;   


extern "C" void app_main(void) {

    tensor_arena = (uint8_t*)heap_caps_malloc(
    tensor_arena_size,
    MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT
);

if (tensor_arena == nullptr) {
    //printf("ERROR: Failed to allocate tensor arena in PSRAM\n");
    //printf("Free PSRAM: %u bytes\n",
          // (unsigned)heap_caps_get_free_size(MALLOC_CAP_SPIRAM));
    return;
}

//printf("Tensor arena allocated in PSRAM: %u bytes\n",
       //(unsigned)tensor_arena_size);
    //Serial.begin(115200);
    uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_PORT, 4096, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);

    

    // Load model
    const tflite::Model* model = tflite::GetModel(parallel_model_partition_3_tflite);
    if (model->version() != TFLITE_SCHEMA_VERSION){
        //printf("Model version mismatch!\n");
        return;
    }

    // Resolver (can optimize later)
    tflite::MicroMutableOpResolver<14> resolver;

resolver.AddShape();
resolver.AddStridedSlice();
resolver.AddPack();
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
       //printf("Model size: %d\n", serial_model_partition_3_tflite_len);
       //printf("AllocateTensors() failed\n");
       //printf("Arena size: %d\n", tensor_arena_size);
       //printf("Free heap: %ld\n", esp_get_free_heap_size());
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    //printf("Model loaded!\n");


         while(1) {
            int len = uart_read_bytes(UART_PORT, in_array, 1600, 1000 / portTICK_PERIOD_MS);
            if (len > 0)
            {
               //printf("Bytes Received -> %d\n", len);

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
