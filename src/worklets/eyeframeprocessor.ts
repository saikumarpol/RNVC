import * as ONNX from "onnxruntime-react-native";
import { runOnJS } from "react-native-reanimated";
import type { Frame } from "react-native-vision-camera";
import { runAtTargetFps } from "react-native-vision-camera";

export interface DetectionResult {
  detected: boolean;
  confidence: number;
  centered: boolean;
  brightness: number;
  blurScore: number;
  lightStatus: "low" | "good" | "high";
  blurStatus: "good" | "bad";
  colorStatus: "warm" | "good";
  cct: number;
  source: "vision-camera";
  processingTimeMs: number;
}

export interface FrameProcessorState {
  roiX: number;
  roiY: number;
  roiWidth: number;
  roiHeight: number;
  targetFps: number;
  modelInputSize: number;
}

const MODEL_INPUT_SIZE = 640;
const CONF_THRESHOLD = 0.25;

// Global state object - most reliable for worklets
const globalState = {
  session: null as ONNX.InferenceSession | null,
  resizeFn: null as any,
  ready: false,
};

export function initializeFrameProcessing(
  session: ONNX.InferenceSession,
  resize: any,
) {
  globalState.session = session;
  globalState.resizeFn = resize;
  globalState.ready = true;
  console.log("[FrameProcessor] ✅ FULLY INITIALIZED");
}

export function cleanupFrameProcessing() {
  globalState.session = null;
  globalState.resizeFn = null;
  globalState.ready = false;
}

const runInference = async (
  tensorData: Float32Array,
): Promise<{
  detected: boolean;
  confidence: number;
  centered: boolean;
}> => {
  if (!globalState.session)
    return { detected: false, confidence: 0, centered: false };

  try {
    const tensor = new ONNX.Tensor("float32", tensorData, [
      1,
      3,
      MODEL_INPUT_SIZE,
      MODEL_INPUT_SIZE,
    ]);
    const outputs = await globalState.session.run({
      [globalState.session.inputNames[0]]: tensor,
    });

    const out = outputs[globalState.session.outputNames[0]];
    const data = out.data as Float32Array;
    const numPreds = out.dims?.[2] || 0;

    let maxConf = 0;
    let bestCx = 0.5,
      bestCy = 0.5,
      bestW = 0,
      bestH = 0;

    for (let i = 0; i < numPreds; i++) {
      const conf = data[numPreds * 4 + i];
      if (conf > maxConf) {
        maxConf = conf;
        bestCx = data[i];
        bestCy = data[numPreds + i];
        bestW = data[numPreds * 2 + i];
        bestH = data[numPreds * 3 + i];
      }
    }

    if (bestCx > 1) {
      bestCx /= MODEL_INPUT_SIZE;
      bestCy /= MODEL_INPUT_SIZE;
      bestW /= MODEL_INPUT_SIZE;
      bestH /= MODEL_INPUT_SIZE;
    }

    const centered =
      Math.abs(bestCx - 0.5) < 0.2 &&
      Math.abs(bestCy - 0.5) < 0.2 &&
      bestW > 0.15 &&
      bestH > 0.15;

    return {
      detected: maxConf > CONF_THRESHOLD,
      confidence: Number(maxConf.toFixed(3)),
      centered,
    };
  } catch (e) {
    console.error("[ONNX Error]", e);
    return { detected: false, confidence: 0, centered: false };
  }
};

export function processEyeFrame(
  frame: Frame,
  stateRef: { current: FrameProcessorState },
  onDetection: (result: DetectionResult) => void,
) {
  "worklet";

  if (!globalState.ready || !globalState.resizeFn || !globalState.session)
    return;

  runAtTargetFps(5, () => {
    "worklet";

    const start = Date.now();
    let resized: any = null;

    try {
      const { roiX, roiY, roiWidth, roiHeight } = stateRef.current;

      resized = globalState.resizeFn(frame, {
        crop: { x: roiX, y: roiY, width: roiWidth, height: roiHeight },
        scale: { width: MODEL_INPUT_SIZE, height: MODEL_INPUT_SIZE },
        pixelFormat: "rgb",
        dataType: "uint8",
      });

      if (!resized) return;

      console.log("[Worklet] ✅ Resize SUCCESS");

      const pixels = MODEL_INPUT_SIZE * MODEL_INPUT_SIZE;
      const tensorF32 = new Float32Array(3 * pixels);
      const r = 0,
        g = pixels,
        b = pixels * 2;

      for (let i = 0; i < pixels; i++) {
        const src = i * 3;
        tensorF32[r + i] = resized[src] / 255.0;
        tensorF32[g + i] = resized[src + 1] / 255.0;
        tensorF32[b + i] = resized[src + 2] / 255.0;
      }

      const quality = analyzeQuality(resized, MODEL_INPUT_SIZE);
      console.log(
        `[Quality] Bright:${quality.brightness} Blur:${quality.blurScore}`,
      );

      runOnJS(runInference)(tensorF32)
        .then((inf) => {
          const result: DetectionResult = {
            ...inf,
            ...quality,
            source: "vision-camera",
            processingTimeMs: Date.now() - start,
          };
          console.log("[Detection] Sending to UI:", result);
          runOnJS(onDetection)(result);
        })
        .catch((e) => console.error("[Inference Error]", e))
        .finally(() => {
          if (resized?.dispose) resized.dispose();
        });
    } catch (e: any) {
      console.error("[FrameProcessor Error]", e?.message || e);
    } finally {
      if (resized?.dispose) resized.dispose();
    }
  });
}

function analyzeQuality(rgbData: Uint8Array, size: number) {
  "worklet";
  try {
    let sumLum = 0;
    let edgeSum = 0;
    let edgeCount = 0;
    const gray = new Float32Array(size * size);

    for (let i = 0; i < size * size; i++) {
      const idx = i * 3;
      const lum =
        0.299 * rgbData[idx] +
        0.587 * rgbData[idx + 1] +
        0.114 * rgbData[idx + 2];
      gray[i] = lum;
      sumLum += lum;
    }

    const brightness = Math.round(sumLum / (size * size));

    for (let y = 1; y < size - 1; y++) {
      for (let x = 1; x < size - 1; x++) {
        const idx = y * size + x;
        const lap = Math.abs(
          4 * gray[idx] -
            gray[idx - size] -
            gray[idx + size] -
            gray[idx - 1] -
            gray[idx + 1],
        );
        edgeSum += lap;
        edgeCount++;
      }
    }

    const blurScore = Math.min(
      100,
      Math.round(edgeSum / Math.max(edgeCount, 1)),
    );

    return {
      brightness,
      blurScore,
      lightStatus: brightness < 80 ? "low" : brightness > 210 ? "high" : "good",
      blurStatus: blurScore > 22 ? "good" : "bad",
      colorStatus: "good" as const,
      cct: 5500,
    };
  } catch (e) {
    console.error("[analyzeQuality Error]", e);
    return {
      brightness: 120,
      blurScore: 40,
      lightStatus: "good",
      blurStatus: "good",
      colorStatus: "good" as const,
      cct: 5500,
    };
  }
}
