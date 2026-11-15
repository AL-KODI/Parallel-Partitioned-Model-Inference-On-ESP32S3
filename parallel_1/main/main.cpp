#include "parallel_model_partition_0.h"
#include "driver/uart.h"

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include <stdio.h>

#include "nvs_flash.h"
#include "esp_event.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_now.h"
#include "esp_log.h"
#include "esp_err.h"

//##################################################################################
#include "led_strip.h"

#define LED_GPIO 48   // 38 on v1.0 boards

static led_strip_handle_t led;

static void led_init(void)
{
    led_strip_config_t cfg = {};
    cfg.strip_gpio_num = LED_GPIO;
    cfg.max_leds = 1;

    led_strip_rmt_config_t rmt = {};
    rmt.resolution_hz = 10 * 1000 * 1000;

    ESP_ERROR_CHECK(led_strip_new_rmt_device(&cfg, &rmt, &led));
    led_strip_clear(led);
}

static const uint8_t colors[10][3] = {   // R, G, B (keep values low, the LED is bright)
    {16,  0,  0},  // 0 red
    { 0, 16,  0},  // 1 green
    { 0,  0, 16},  // 2 blue
    {16, 16,  0},  // 3 yellow
    { 0, 16, 16},  // 4 cyan
    {16,  0, 16},  // 5 magenta
    {16,  6,  0},  // 6 orange
    {10,  0, 16},  // 7 purple
    { 8, 16,  8},  // 8 light green
    {16, 16, 16},  // 9 white
};

static void show_result(int r)
{
    if (r < 0 || r > 9) { led_strip_clear(led); return; }
    led_strip_set_pixel(led, 0, colors[r][0], colors[r][1], colors[r][2]);
    led_strip_refresh(led);
}

//##################################################################################


//#include "tensorflow/lite/version.h"
#define UART_PORT UART_NUM_0
constexpr int tensor_arena_size = 100 * 1024;
uint8_t tensor_arena[tensor_arena_size];


static int8_t message[5408];
static uint8_t pckt[170]; 
#define ESPNOW_CHANNEL 1

static  volatile bool final_result_received = false;
static int8_t final_result = -1;

static uint8_t receiver_mac[ESP_NOW_ETH_ALEN] = {
    0x80, 0xB5, 0x4E, 0xC1, 0x1A, 0xAC
};

static uint8_t receiver_mac_2[ESP_NOW_ETH_ALEN] = {
    0x98, 0xC3, 0x77, 0xB5, 0xDD, 0xD8
};

static uint8_t boradcast_mac[ESP_NOW_ETH_ALEN] = {
    //80:B5:4E:C1:19:D4
    0x80, 0xB5, 0x4E, 0xC1, 0x19, 0xD4
};

static const char *TAG = "ESPNOW_TX";
static volatile bool send_done = false;
static volatile esp_now_send_status_t last_status =
    ESP_NOW_SEND_FAIL;

static void espnow_send_cb(
    const esp_now_send_info_t *tx_info,
    esp_now_send_status_t status)
{
    last_status = status;
    send_done = true;
}

static void espnow_recv_cb(
    const esp_now_recv_info_t *recv_info,
    const uint8_t *data,
    int len)
{
    if (recv_info == NULL || data == NULL || len <= 0) {
            return;
    }
    if(memcmp(recv_info->src_addr, boradcast_mac, 6) == 0){   
        final_result = data[0];
        final_result_received = true;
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


tflite::MicroInterpreter* interpreter;
TfLiteTensor* input;
TfLiteTensor* output;
u_int8_t in_array[784];
u_int8_t label = 0;   
u_int8_t max = 0;   


extern "C" void app_main(void){

    esp_err_t ret = nvs_flash_init();

    if (ret == ESP_ERR_NVS_NO_FREE_PAGES ||
        ret == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        ret = nvs_flash_init();
    }

    ESP_ERROR_CHECK(ret);

    wifi_init();
    led_init();
    
    ESP_ERROR_CHECK(esp_now_init());
    ESP_ERROR_CHECK(esp_now_register_recv_cb(espnow_recv_cb));
    ESP_ERROR_CHECK(esp_now_register_send_cb(espnow_send_cb));

    esp_now_peer_info_t peer = {0};

    memcpy(peer.peer_addr, receiver_mac, ESP_NOW_ETH_ALEN);
    peer.channel = ESPNOW_CHANNEL;
    peer.ifidx = WIFI_IF_STA;
    peer.encrypt = false;
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
    memcpy(peer.peer_addr, receiver_mac_2, ESP_NOW_ETH_ALEN);
    ESP_ERROR_CHECK(esp_now_add_peer(&peer));
   



    //Serial.begin(115200);
    uart_config_t uart_config = {
        .baud_rate = 115200,
        .data_bits = UART_DATA_8_BITS,
        .parity    = UART_PARITY_DISABLE,
        .stop_bits = UART_STOP_BITS_1,
        .flow_ctrl = UART_HW_FLOWCTRL_DISABLE
    };
    uart_driver_install(UART_PORT, 784, 0, 0, NULL, 0);
    uart_param_config(UART_PORT, &uart_config);

    

    // Load model
    const tflite::Model* model = tflite::GetModel(parallel_model_partition_0_tflite);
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
      //  printf("Model size: %d\n", serial_model_partition_1_tflite_len);
       // printf("AllocateTensors() failed\n");
        //printf("Arena size: %d\n", tensor_arena_size);
       // printf("Free heap: %ld\n", esp_get_free_heap_size());
        return;
    }

    input = interpreter->input(0);
    output = interpreter->output(0);

    //printf("Model loaded!\n");


         while(1) {
            int wait = 0;
            int len = uart_read_bytes(UART_PORT, in_array, 784, 200 / portTICK_PERIOD_MS);
            if (len > 0)
            {                  
                for (int i = 0; i < 784; i++) {
                     input->data.int8[i] = (int8_t)((int)in_array[i] - 128);
                }

                
                  if (interpreter->Invoke() != kTfLiteOk) {
                     // printf("Invoke failed!\n");
                      return;
                  }

                  memcpy(message, output->data.int8, 5408);

                  
                
                   /*  uart_write_bytes(
                        UART_PORT,
                        (const char *)output->data.int8,
                        output->bytes
                    );*/
                
                //printf("\n");
                //  vTaskDelay(10/portTICK_PERIOD_MS);
                  
                    int offset = 0;
                    int pckt_count = 0;
                    final_result = -1;
                    final_result_received = false;
                    while (1)
                    {
                        if(pckt_count >= 32){
                            break;
                        }
                        send_done = false;
                        pckt[0] = (uint8_t)pckt_count;
                        memcpy(pckt + 1, message + offset, 169);
                        esp_err_t err = esp_now_send(
                            receiver_mac,
                            pckt,
                            170
                        );

                        

                        if (err == ESP_OK) {
                        // Wait for the MAC-layer send callback.
                        int wait_ms = 0;

                        while (!send_done && wait_ms < 500) {
                            vTaskDelay(pdMS_TO_TICKS(10));
                            wait_ms += 10;
                        }

                        if (!send_done) {
                            ESP_LOGW(TAG, "Send callback timed out");
                        
                        } else if (last_status == ESP_NOW_SEND_SUCCESS) {
                            offset += 169;
                            pckt_count += 1;
                            
                            ESP_LOGI(TAG, "Send succeeded %d",pckt_count);
                        } else {
                            ESP_LOGW(TAG, "Send failed");
                             
                       
                        }
                        } else {
                            ESP_LOGE(TAG, "esp_now_send: %s",
                                    esp_err_to_name(err));
                        }


                    }
                    offset = 0;
                    pckt_count = 0;
                    while (1)
                    {
                        if(pckt_count >= 32){
                            break;
                        }
                        send_done = false;
                        pckt[0] = (uint8_t)pckt_count;
                        memcpy(pckt + 1, message + offset, 169);
                        esp_err_t err = esp_now_send(
                            receiver_mac_2,
                            pckt,
                            170
                        );

                        

                        if (err == ESP_OK) {
                        // Wait for the MAC-layer send callback.
                        int wait_ms = 0;

                        while (!send_done && wait_ms < 500) {
                            vTaskDelay(pdMS_TO_TICKS(10));
                            wait_ms += 10;
                        }

                        if (!send_done) {
                            ESP_LOGW(TAG, "Send callback timed out");
                        
                        } else if (last_status == ESP_NOW_SEND_SUCCESS) {
                            offset += 169;
                            pckt_count += 1;
                            
                            ESP_LOGI(TAG, "Send succeeded %d",pckt_count);
                        } else {
                            ESP_LOGW(TAG, "Send failed");
                             
                       
                        }
                        } else {
                            ESP_LOGE(TAG, "esp_now_send: %s",
                                    esp_err_to_name(err));
                        }


                    }
                    while(1){
                        if(final_result_received){
                            if((final_result > -1) && (final_result < 10)){
                                //Final Action
                                show_result(final_result);

                                final_result = -1;
                                final_result_received = false;
                                break;
                            }else{
                                final_result = -1;
                                final_result_received = false;
                                break;
                            }
                        }
                        if(wait > 10000)
                        {
                            final_result = -1;
                            final_result_received = false;
                            break;
                        }
                        wait += 10;
                        vTaskDelay(pdMS_TO_TICKS(10));
                    }

                    

                  
                
            }

        }   
}


