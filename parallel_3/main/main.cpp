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
//=========================================================================================================
#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_mac.h"
#include "esp_log.h"
#include "esp_err.h"
//#include "tensorflow/lite/version.h"

static const char *TAG = "ESPNOW_RX";
static int8_t message[1600];
static int8_t msg_buffer[1600];
static int8_t in_array[1600];
static volatile bool frame_ready = false;
#define ESPNOW_CHANNEL 1
#define PKT_PAYLOAD   200
#define PKT_HEADER    1
#define PKTS_PER_FRAME 8

static uint8_t rx_mask = 0; 

static void espnow_recv_cb(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int len)
{
    if (recv_info == NULL || data == NULL || len <= 0) {
        return;
    }

    if (len != PKT_HEADER + PKT_PAYLOAD) {
        return;
    }

    uint8_t idx = data[0];
    if (idx >= PKTS_PER_FRAME) {
        return;
    }

    if (idx == 0) rx_mask = 0; //mask clear at the beginig of the transmission of packet 0. this use when previous transmission failed on middle.

    memcpy(message + idx * PKT_PAYLOAD, data + PKT_HEADER, PKT_PAYLOAD);
    rx_mask |= (1u << idx);

    if (rx_mask == 0xFFu) {   // all 32 packets received
        // Drop this frame if the main loop hasn't consumed the last one.
        if (!frame_ready) {
            memcpy(msg_buffer, message, sizeof(msg_buffer));
            frame_ready = true;
        }
        rx_mask = 0;
    }
}

static void wifi_init(void)
{
    ESP_ERROR_CHECK(esp_netif_init());
    ESP_ERROR_CHECK(esp_event_loop_create_default());

    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    ESP_ERROR_CHECK(esp_wifi_init(&cfg));

    ESP_ERROR_CHECK(esp_wifi_set_storage(WIFI_STORAGE_RAM));
    ESP_ERROR_CHECK(esp_wifi_set_mode(WIFI_MODE_STA));
    ESP_ERROR_CHECK(esp_wifi_start());

    ESP_ERROR_CHECK(
        esp_wifi_set_channel(ESPNOW_CHANNEL, WIFI_SECOND_CHAN_NONE)
    );
}

#define UART_PORT UART_NUM_0
constexpr size_t tensor_arena_size = 300 * 1024;
uint8_t* tensor_arena = nullptr;


tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;

u_int8_t label = 0;   
u_int8_t max = 0;   


extern "C" void app_main(void) {

    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    ESP_ERROR_CHECK(ret);

    wifi_init();

    uint8_t mac[6];
    ESP_ERROR_CHECK(esp_read_mac(mac, ESP_MAC_WIFI_STA));
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));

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
           if(frame_ready){
            //ESP_LOG_BUFFER_HEX(TAG, msg_buffer, sizeof(msg_buffer));
            //========================================================================================================
            
            
                //printf("Bytes Received -> %d\n", len);
                for (int i = 0; i < 25; i++) {
                    memcpy(in_array + i*64,      msg_buffer + i*32,       32);  // COM3 channels 0-31
                    memcpy(in_array + i*64 + 32, msg_buffer + 800 + i*32, 32);  // COM5 channels 32-63
                }
               
                memcpy(input->data.int8, in_array, 1600);
                
                if (interpreter->Invoke() != kTfLiteOk) {
                      //printf("Invoke failed!\n");
                    return;
                }
                uart_write_bytes(
                        UART_PORT,
                        (const char *)output->data.int8,
                        output->bytes
                    );
                frame_ready = false;
                vTaskDelay(10/portTICK_PERIOD_MS);

            }else{
                vTaskDelay(1);
            }

        }   
}
