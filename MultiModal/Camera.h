// Camera.h - OV2640 setup and frame capture over DCMI.
//
// camBegin() configures the sensor and the capture hardware. camCapture() returns the next
// frame as 8-bit grayscale in grayBuf. Capture uses DMA, which grabs the next frame while the
// current one is processed. If DMA times out twice in a row, capture switches to CPU polling
// with a slower sensor clock.
//
// The sensor is configured over SCCB (an I2C-compatible bus, Wire1 on the Portenta). Its
// registers are split into two banks: register 0xFF selects bank 0 (DSP) or bank 1 (sensor),
// so every write sequence below starts by selecting the bank it needs.
#ifndef CAMERA_H
#define CAMERA_H

#include <Wire.h>
#include "stm32h7xx_hal.h"
#include "OV2640Tables.h"

#if STREAM_320X240
#define IMG_W 320
#define IMG_H 240
#else
#define IMG_W 160
#define IMG_H 120
#endif

#define RAW_BYTES (IMG_W * IMG_H * 2)      // sensor output is YUV422: 2 bytes per pixel
#define RAW_WORDS (RAW_BYTES / 4)
#define GRAY_BYTES (IMG_W * IMG_H)

#define OV2640_ADDR 0x30                   // 7-bit SCCB address of the OV2640
#define POLLING_CLKRC 0x07                 // slowest sensor clock, for the polling fallback

// Both buffers are aligned to 32 bytes, the cache line size of the M7, so the cache
// invalidation in waitDMA() only touches lines that belong to rawBuf.
uint8_t rawBuf[RAW_BYTES] __attribute__((aligned(32)));    // DMA target (YUV422)
uint8_t grayBuf[GRAY_BYTES] __attribute__((aligned(32)));  // Y channel of the last frame

static DCMI_HandleTypeDef hdcmi;
static DMA_HandleTypeDef hdmaDcmi;
static bool dmaOk = false;                // false = capture by polling
static bool armed = false;                // a DMA transfer is running
static unsigned long dmaStartMs = 0;      // millis() when the current transfer was started
static uint8_t dmaTimeoutsInRow = 0;      // DMA failures since the last good frame

// ---------------------------------------------------------------- sensor registers (SCCB over Wire1)
// Writes one register in the currently selected bank.
static void camWriteReg(uint8_t reg, uint8_t val) {
  Wire1.beginTransmission(OV2640_ADDR);
  Wire1.write(reg);
  Wire1.write(val);
  Wire1.endTransmission();
}

// Reads one register in the currently selected bank. Returns 0xFF if the sensor does not answer.
static uint8_t camReadReg(uint8_t reg) {
  Wire1.beginTransmission(OV2640_ADDR);
  Wire1.write(reg);
  Wire1.endTransmission();
  Wire1.requestFrom(OV2640_ADDR, 1);
  return Wire1.available() ? Wire1.read() : 0xFF;
}

// CLKRC (bank 1, reg 0x11): clock divider, 0x80 bit = double clock.
static void camSetClock(uint8_t v) {
  camWriteReg(0xFF, 0x01);
  camWriteReg(0x11, v);
}

// ---------------------------------------------------------------- DCMI + DMA
// DCMI is the STM32 parallel camera interface. It samples the 8 data lines on every pixel
// clock and uses HREF / VSYNC to find the start of each line and frame.
static void initDCMI() {
  __HAL_RCC_DCMI_CLK_ENABLE();
  __HAL_RCC_GPIOA_CLK_ENABLE();
  __HAL_RCC_GPIOH_CLK_ENABLE();
  __HAL_RCC_GPIOI_CLK_ENABLE();

  GPIO_InitTypeDef gpio = {0};
  gpio.Mode = GPIO_MODE_AF_PP;
  gpio.Pull = GPIO_NOPULL;
  gpio.Speed = GPIO_SPEED_FREQ_VERY_HIGH;
  gpio.Alternate = GPIO_AF13_DCMI;

  gpio.Pin = GPIO_PIN_4 | GPIO_PIN_6;                                     // PA4 HREF, PA6 PCLK
  HAL_GPIO_Init(GPIOA, &gpio);
  gpio.Pin = GPIO_PIN_4 | GPIO_PIN_5 | GPIO_PIN_6 | GPIO_PIN_7;           // PI5 VSYNC, PI4/6/7 D5/D6/D7
  HAL_GPIO_Init(GPIOI, &gpio);
  gpio.Pin = GPIO_PIN_9 | GPIO_PIN_10 | GPIO_PIN_11 | GPIO_PIN_12 | GPIO_PIN_14;  // D0..D4
  HAL_GPIO_Init(GPIOH, &gpio);

  hdcmi.Instance = DCMI;
  hdcmi.Init.SynchroMode = DCMI_SYNCHRO_HARDWARE;
  hdcmi.Init.PCKPolarity = DCMI_PCKPOLARITY_RISING;
  hdcmi.Init.VSPolarity = DCMI_VSPOLARITY_LOW;
  hdcmi.Init.HSPolarity = DCMI_HSPOLARITY_LOW;
  hdcmi.Init.CaptureRate = DCMI_CR_ALL_FRAME;
  hdcmi.Init.ExtendedDataMode = DCMI_EXTEND_DATA_8B;
  hdcmi.Init.JPEGMode = DCMI_JPEG_DISABLE;
  hdcmi.Init.ByteSelectMode = DCMI_BSM_ALL;
  hdcmi.Init.ByteSelectStart = DCMI_OEBS_ODD;
  hdcmi.Init.LineSelectMode = DCMI_LSM_ALL;
  hdcmi.Init.LineSelectStart = DCMI_OELS_ODD;
  HAL_DCMI_Init(&hdcmi);

  // Both syncs are low during blanking, pixel data is sampled on the rising PCLK edge.
  DCMI->CR &= ~(DCMI_CR_CAPTURE | DCMI_CR_ENABLE | DCMI_CR_VSPOL | DCMI_CR_HSPOL);
  DCMI->CR |= DCMI_CR_PCKPOL;
}

// DMA2 stream 1 moves the words from the DCMI data register into rawBuf without the CPU.
// One transfer is exactly one frame (RAW_WORDS words), after which the stream stops itself.
static void initDMA() {
  __HAL_RCC_DMA2_CLK_ENABLE();
  hdmaDcmi.Instance = DMA2_Stream1;
  hdmaDcmi.Init.Request = DMA_REQUEST_DCMI;
  hdmaDcmi.Init.Direction = DMA_PERIPH_TO_MEMORY;
  hdmaDcmi.Init.PeriphInc = DMA_PINC_DISABLE;
  hdmaDcmi.Init.MemInc = DMA_MINC_ENABLE;
  hdmaDcmi.Init.PeriphDataAlignment = DMA_PDATAALIGN_WORD;
  hdmaDcmi.Init.MemDataAlignment = DMA_MDATAALIGN_WORD;
  hdmaDcmi.Init.Mode = DMA_NORMAL;
  hdmaDcmi.Init.Priority = DMA_PRIORITY_HIGH;
  hdmaDcmi.Init.FIFOMode = DMA_FIFOMODE_ENABLE;
  hdmaDcmi.Init.FIFOThreshold = DMA_FIFO_THRESHOLD_FULL;
  hdmaDcmi.Init.MemBurst = DMA_MBURST_INC4;
  hdmaDcmi.Init.PeriphBurst = DMA_PBURST_SINGLE;
  dmaOk = (HAL_DMA_Init(&hdmaDcmi) == HAL_OK);
}

// Start capturing the next frame into rawBuf (DCMI waits for the next VSYNC).
static bool armDMA() {
  DCMI->CR &= ~(DCMI_CR_CAPTURE | DCMI_CR_ENABLE);
  DCMI->ICR = 0x1F;
  DMA_Stream_TypeDef *s = (DMA_Stream_TypeDef *)hdmaDcmi.Instance;
  s->CR &= ~DMA_SxCR_EN;
  uint32_t guard = 1000000;                      // the stream must be fully stopped before it is reloaded
  while ((s->CR & DMA_SxCR_EN) && guard--) {}
  if (s->CR & DMA_SxCR_EN) { armed = false; return false; }
  DMA2->LIFCR = 0x0F40;                          // clear all stream 1 flags (FE, DME, TE, HT, TC)
  s->PAR = (uint32_t)(uintptr_t)&DCMI->DR;
  s->M0AR = (uint32_t)(uintptr_t)rawBuf;
  s->NDTR = RAW_WORDS;
  s->CR |= DMA_SxCR_EN;
  DCMI->CR |= DCMI_CR_ENABLE;
  DCMI->CR |= DCMI_CR_CM | DCMI_CR_CAPTURE;      // snapshot mode, starts at next VSYNC
  dmaStartMs = millis();
  armed = true;
  return true;
}

// Stops the DCMI and the DMA stream, used when a frame never arrives.
static void abortDMA() {
  DCMI->CR &= ~(DCMI_CR_CAPTURE | DCMI_CR_ENABLE);
  DMA_Stream_TypeDef *s = (DMA_Stream_TypeDef *)hdmaDcmi.Instance;
  s->CR &= ~DMA_SxCR_EN;
  while (s->CR & DMA_SxCR_EN) {}
  armed = false;
}

// Wait for the running DMA transfer. false = timeout or DMA error.
static bool waitDMA() {
  DMA_Stream_TypeDef *s = (DMA_Stream_TypeDef *)hdmaDcmi.Instance;
  while (s->CR & DMA_SxCR_EN) {                  // EN clears itself when the transfer completes
    if (millis() - dmaStartMs > 1000) { abortDMA(); return false; }
  }
  armed = false;
  if (s->NDTR != 0) return false;                // EN also clears on a DMA error
  // The DMA writes to RAM behind the data cache, so the cached copy of rawBuf is discarded
  // before the CPU reads the new frame.
  SCB_InvalidateDCache_by_Addr((uint32_t *)rawBuf, RAW_BYTES);
  return true;
}

// CPU polling capture into rawBuf. Only works with slow pixel clocks, as the CPU has to empty
// the DCMI FIFO before it overflows. Returns false for an incomplete frame.
static bool capturePolling() {
  uint32_t *dest = (uint32_t *)rawBuf;
  uint32_t n = 0, idleSpins = 0;
  DCMI->CR &= ~(DCMI_CR_CAPTURE | DCMI_CR_ENABLE);
  DCMI->ICR = 0x1F;
  DCMI->CR |= DCMI_CR_ENABLE;
  DCMI->CR |= DCMI_CR_CM | DCMI_CR_CAPTURE;
  unsigned long t0 = millis();
  while (n < RAW_WORDS) {
    if (DCMI->SR & DCMI_SR_FNE) {
      dest[n++] = DCMI->DR;
    } else {
      uint32_t ris = DCMI->RISR;
      if (ris & 0x02) break;                                   // FIFO overrun
      if ((ris & 0x01) && !(DCMI->SR & DCMI_SR_FNE)) break;    // frame ended early
      if ((++idleSpins & 0xFFFF) == 0 && millis() - t0 > 3000) break;
    }
  }
  DCMI->CR &= ~DCMI_CR_CAPTURE;
  return n == RAW_WORDS;
}

// Keep the Y bytes of the YUYV frame: rawBuf -> grayBuf.
// Each 32-bit word holds two pixels (Y0 U Y1 V), so every word produces two gray bytes.
static void convertToGray() {
  const uint32_t *src = (const uint32_t *)rawBuf;
  uint16_t *dst = (uint16_t *)grayBuf;
  for (uint32_t i = 0; i < RAW_WORDS; i++) {
    uint32_t w = src[i];                         // bytes: Y0 U Y1 V
    dst[i] = (uint16_t)((w & 0xFF) | (((w >> 16) & 0xFF) << 8));
  }
}

// ---------------------------------------------------------------- public
// Configure the sensor and the capture hardware. Returns true if the OV2640 answered.
bool camBegin() {
  Wire1.begin();
  Wire1.setClock(100000);

  camWriteReg(0xFF, 0x01);                       // sensor bank, software reset
  camWriteReg(0x12, 0x80);
  delay(200);                                    // the sensor needs time to come out of reset

  // Resolution, windowing and image settings from the ST driver tables (OV2640Tables.h).

#if STREAM_320X240
  const uint8_t (*table)[2] = OV2640_QVGA_TABLE;
  const int numRegs = sizeof(OV2640_QVGA_TABLE) / sizeof(OV2640_QVGA_TABLE[0]);
#else
  const uint8_t (*table)[2] = OV2640_QQVGA_TABLE;
  const int numRegs = sizeof(OV2640_QQVGA_TABLE) / sizeof(OV2640_QQVGA_TABLE[0]);
#endif
  for (int i = 0; i < numRegs; i++) {
    camWriteReg(table[i][0], table[i][1]);
    delay(1);
  }

  camWriteReg(0xFF, 0x00);
  camWriteReg(0xDA, 0x00);                       // uncompressed YUV422 (table ends in RGB565)
  camWriteReg(0xD3, CAM_DVP_DIV);                // pixel clock divider (bank 0)
  camSetClock(CAM_CLKRC);
  delay(200);                                    // let the new clock settle before the ID read

  camWriteReg(0xFF, 0x01);
  bool found = (camReadReg(0x0A) == 0x26);       // product ID high byte

  initDCMI();
  initDMA();
  return found;
}

// Called on every DMA failure: two in a row switch capture to polling for good. The sensor
// clock is slowed down at the same time, as polling cannot keep up with the DMA clock.
static void dmaFailed() {
  if (++dmaTimeoutsInRow >= 2) {
    dmaOk = false;
    camSetClock(POLLING_CLKRC);
  }
}

// Capture one frame into grayBuf. Returns false if no frame was captured this time.
//
// With DMA, the transfer for the next frame is started as soon as the current one has been
// converted. The sensor then fills rawBuf while the main loop runs the models, so the next
// call usually only waits for the remainder of that frame.
bool camCapture() {
  if (dmaOk) {
    if (!armed && !armDMA()) { dmaFailed(); return false; }
    if (!waitDMA()) { dmaFailed(); return false; }
    dmaTimeoutsInRow = 0;
    convertToGray();
    armDMA();                                    // next frame is captured while this one is processed
  } else {
    if (!capturePolling()) return false;
    convertToGray();
  }
  return true;
}

#endif  // CAMERA_H
