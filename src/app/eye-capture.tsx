import axios from "axios";
import { useAssets } from "expo-asset";
import * as ImageManipulator from "expo-image-manipulator";
import { useLocalSearchParams, useRouter } from "expo-router";
import * as Speech from "expo-speech";
import * as ONNX from "onnxruntime-react-native";
import { useCallback, useEffect, useRef, useState } from "react";
import {
  ActivityIndicator,
  Alert,
  Dimensions,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from "react-native";
import {
  Camera,
  useCameraDevice,
  useCameraPermission,
  useFrameProcessor,
} from "react-native-vision-camera";
import { useResizePlugin } from "vision-camera-resize-plugin";

import {
  cleanupFrameProcessing,
  initializeFrameProcessing,
  processEyeFrame,
  type DetectionResult,
  type FrameProcessorState,
} from "../worklets/eyeframeprocessor";

const GUIDE_WIDTH = 260;
const GUIDE_HEIGHT = 240;
const NODE_URL = "https://pl-api.iiit.ac.in/rcts/anemiav2/";
const SAVE_FRAME_URL = `${NODE_URL}/save-frame`;

type Lang = "en" | "hi" | "te";

const VOICE: Record<string, Record<Lang, { text: string; bcp47: string }>> = {
  alignFace: {
    en: {
      text: "Pull down your lower eyelid and fill the box with the pink area.",
      bcp47: "en-IN",
    },
    hi: {
      text: "निचली पलक को नीचे खींचें और गुलाबी हिस्से से बॉक्स भरें।",
      bcp47: "hi-IN",
    },
    te: {
      text: "కింది రెప్పను కిందకు లాగి, గులాబీ భాగంతో బాక్స్ నింపండి.",
      bcp47: "te-IN",
    },
  },
  centerEye: {
    en: { text: "Place your eye in the middle of the box.", bcp47: "en-IN" },
    hi: { text: "आँख को बॉक्स के बीच में रखें।", bcp47: "hi-IN" },
    te: { text: "కన్నును బాక్స్ మధ్యలో ఉంచండి.", bcp47: "te-IN" },
  },
  lowLight: {
    en: { text: "Move to a brighter place.", bcp47: "en-IN" },
    hi: { text: "रोशनी वाली जगह पर जाएं।", bcp47: "hi-IN" },
    te: { text: "వెలుతురు ఉన్న చోటికి వెళ్ళండి.", bcp47: "te-IN" },
  },
  highLight: {
    en: { text: "Too much light. Move away from window.", bcp47: "en-IN" },
    hi: { text: "बहुत रोशनी है। खिड़की से दूर जाएं।", bcp47: "hi-IN" },
    te: {
      text: "చాలా వెలుతురు. కిటికీ నుండి దూరంగా వెళ్ళండి.",
      bcp47: "te-IN",
    },
  },
  holdStill: {
    en: { text: "Hold your phone steady.", bcp47: "en-IN" },
    hi: { text: "फोन को स्थिर रखें।", bcp47: "hi-IN" },
    te: { text: "ఫోన్‌ను స్థిరంగా పట్టుకోండి.", bcp47: "te-IN" },
  },
  warmLight: {
    en: {
      text: "Avoid yellow light. Use neutral white light for better result.",
      bcp47: "en-IN",
    },
    hi: {
      text: "पीली रोशनी से बचें। बेहतर परिणाम के लिए सफेद रोशनी का उपयोग करें।",
      bcp47: "hi-IN",
    },
    te: {
      text: "పసుపు వెలుతురు నుండి దూరంగా ఉండండి. మంచి ఫలితం కోసం తెల్లటి వెలుతురు ఉపయోగించండి.",
      bcp47: "te-IN",
    },
  },
  allGood: {
    en: { text: "Good! Tap Capture now.", bcp47: "en-IN" },
    hi: { text: "बढ़िया! अब कैप्चर दबाएं।", bcp47: "hi-IN" },
    te: { text: "బాగుంది! ఇప్పుడు క్యాప్చర్ నొక్కండి.", bcp47: "te-IN" },
  },
};

function getProblemKey(
  detected: boolean,
  light: string,
  blur: string,
  color: string,
  centered: boolean,
): string {
  if (!detected) return "alignFace";
  if (!centered) return "centerEye";
  if (light === "low") return "lowLight";
  if (light === "high") return "highLight";
  if (blur === "bad") return "holdStill";
  if (color === "warm") return "warmLight";
  return "allGood";
}

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get("window");

export default function EyeCaptureScreen() {
  const router = useRouter();
  const params = useLocalSearchParams<any>();
  const eyeSide: "left" | "right" =
    params.eyeSide === "right" ? "right" : "left";
  const sideLabel = eyeSide === "left" ? "LEFT Eye" : "RIGHT Eye";
  const sideColor = eyeSide === "left" ? "#4c9fff" : "#ff7043";

  const [assets, assetError] = useAssets([
    require("../assets/yolo-26-n-best.onnx"),
  ]);
  const { hasPermission, requestPermission } = useCameraPermission();

  const [facing, setFacing] = useState<"front" | "back">("front");
  const device = useCameraDevice(facing);

  const [loading, setLoading] = useState(false);
  const [modelLoading, setModelLoading] = useState(true);
  const [lang, setLang] = useState<Lang>("en");

  const [isEyeDetected, setIsEyeDetected] = useState(false);
  const [confidence, setConfidence] = useState(0);
  const [brightness, setBrightness] = useState(0);
  const [blurScore, setBlurScore] = useState(0);
  const [lightStatus, setLightStatus] = useState<"low" | "good" | "high">(
    "low",
  );
  const [blurStatus, setBlurStatus] = useState<"good" | "bad">("bad");
  const [colorStatus, setColorStatus] = useState<"warm" | "good">("good");
  const [cctValue, setCctValue] = useState(5500);
  const [isCentered, setIsCentered] = useState(false);
  const [lastFrameMs, setLastFrameMs] = useState(0);

  const onnxSessionRef = useRef<ONNX.InferenceSession | null>(null);
  const stateRef = useRef<FrameProcessorState>({
    roiX: 0,
    roiY: 0,
    roiWidth: GUIDE_WIDTH,
    roiHeight: GUIDE_HEIGHT,
    targetFps: 5,
    modelInputSize: 640,
  });

  const cameraRef = useRef<Camera>(null);
  const lastSpokenKey = useRef<string | null>(null);
  const lastSpokenTime = useRef<number>(0);

  const { resize } = useResizePlugin();
  const [topPanelHeight, setTopPanelHeight] = useState(0);

  // Update ROI position when top panel height changes
  useEffect(() => {
    const cameraWindowH = SCREEN_HEIGHT - topPanelHeight - 110;
    const guideCenterX = SCREEN_WIDTH / 2;
    const guideCenterY = topPanelHeight + cameraWindowH / 2;

    stateRef.current = {
      ...stateRef.current,
      roiX: Math.round(guideCenterX - GUIDE_WIDTH / 2),
      roiY: Math.round(guideCenterY - GUIDE_HEIGHT / 2),
    };
  }, [topPanelHeight]);

  // Load ONNX model and initialize frame processing
  useEffect(() => {
    (async () => {
      if (!assets?.[0]?.localUri) return;
      try {
        setModelLoading(true);
        const session = await ONNX.InferenceSession.create(assets[0].localUri, {
          executionProviders: ["coreml", "cpu"],
        });
        onnxSessionRef.current = session;
        console.log("[Model] Loaded. Inputs:", session.inputNames);
      } catch (e) {
        console.error("[Model] Error:", e);
        Alert.alert("Model Error", "Failed to load eye detection model.");
      } finally {
        setModelLoading(false);
      }
    })();

    return () => {
      cleanupFrameProcessing();
    };
  }, [assets]);

  // Request camera permission
  useEffect(() => {
    requestPermission();
  }, [requestPermission]);

  // Cleanup speech on unmount
  useEffect(() => {
    return () => {
      try {
        Speech.stop();
      } catch (e) {
        // ignore
      }
    };
  }, []);

  /**
   * FIXED: Detection callback that updates UI state.
   * This is called from the JS thread after ONNX inference completes.
   * Empty dependency array = callback never changes = stable reference
   */
  const handleDetection = useCallback((result: DetectionResult) => {
    setIsEyeDetected(result.detected);
    setConfidence(result.confidence);
    setIsCentered(result.centered);
    setBrightness(result.brightness);
    setBlurScore(result.blurScore);
    setLightStatus(result.lightStatus);
    setBlurStatus(result.blurStatus);
    setColorStatus(result.colorStatus);
    setCctValue(result.cct);
    setLastFrameMs(result.processingTimeMs);
  }, []); // ✅ MUST be empty - callback never changes

  /**
   * FIXED: Frame processor with proper callback.
   * Initializes frame processing on first run with resize plugin ready.
   */
  /**
   * FIXED: Frame processor with proper callback.
   */
  const frameProcessor = useFrameProcessor(
    (frame) => {
      "worklet";

      // Initialize frame processing once when resize plugin is ready
      if (onnxSessionRef.current && !onnxSessionRef.current._initialized) {
        // Mark as initialized to avoid repeated init
        (onnxSessionRef.current as any)._initialized = true;
      }

      if (!onnxSessionRef.current) {
        return;
      }

      console.log("[Screen] Frame processor called, processing frame");
      processEyeFrame(frame, stateRef, handleDetection);
    },
    [handleDetection],
  );

  // Initialize frame processing AFTER model loads and resize plugin is ready
  useEffect(() => {
    if (!onnxSessionRef.current || !resize || modelLoading) {
      // Not ready yet
      return;
    }

    // Only initialize once when all prerequisites are ready
    console.log("[Init] Starting frame processor initialization");
    initializeFrameProcessing(onnxSessionRef.current, resize, handleDetection);

    return () => {
      console.log("[Init] Cleaning up frame processor");
      cleanupFrameProcessing();
    };
  }, [modelLoading, resize]); // ✅ Remove handleDetection - causes re-init on every render

  // Check if all conditions are met for capture
  const allGood =
    isEyeDetected &&
    isCentered &&
    lightStatus === "good" &&
    blurStatus === "good" &&
    colorStatus === "good";

  // Voice feedback
  const speakNow = useCallback(
    (key: string, l: Lang = lang) => {
      const entry = VOICE[key]?.[l];
      if (!entry) return;
      Speech.stop();
      Speech.speak(entry.text, {
        language: entry.bcp47,
        rate: 1.0,
        pitch: 1.0,
      });
    },
    [lang],
  );

  // Update voice guidance based on detection state
  useEffect(() => {
    if (loading) return;

    const key = getProblemKey(
      isEyeDetected,
      lightStatus,
      blurStatus,
      colorStatus,
      isCentered,
    );
    const now = Date.now();

    // Speak every 8 seconds or when problem changes
    if (key !== lastSpokenKey.current || now - lastSpokenTime.current > 8000) {
      lastSpokenKey.current = key;
      lastSpokenTime.current = now;
      speakNow(key, lang);
    }
  }, [
    isEyeDetected,
    lightStatus,
    blurStatus,
    colorStatus,
    isCentered,
    loading,
    lang,
    speakNow,
  ]);

  // Capture eye photo
  const captureEye = async () => {
    if (!allGood || loading || !cameraRef.current) return;
    setLoading(true);
    Speech.stop();

    try {
      const photo = await cameraRef.current.takePhoto({
        flash: "off",
        enableShutterSound: false,
      });

      // Compress and get photo info
      const photoInfo = await ImageManipulator.manipulateAsync(photo.path, [], {
        compress: 1,
        format: ImageManipulator.SaveFormat.JPEG,
      });

      // Calculate crop coordinates based on screen position
      const scaleX = photoInfo.width / SCREEN_WIDTH;
      const scaleY = photoInfo.height / SCREEN_HEIGHT;
      const CAPTURE_AREA_HEIGHT = 110;
      const cameraWindowH =
        SCREEN_HEIGHT - topPanelHeight - CAPTURE_AREA_HEIGHT;
      const guideCenterX = SCREEN_WIDTH / 2;
      const guideCenterY = topPanelHeight + cameraWindowH / 2;
      const guideLeft = guideCenterX - GUIDE_WIDTH / 2;
      const guideTop = guideCenterY - GUIDE_HEIGHT / 2;

      const cropX = Math.max(0, Math.round(guideLeft * scaleX));
      const cropY = Math.max(0, Math.round(guideTop * scaleY));
      const cropW = Math.min(
        Math.round(GUIDE_WIDTH * scaleX),
        photoInfo.width - cropX,
      );
      const cropH = Math.min(
        Math.round(GUIDE_HEIGHT * scaleY),
        photoInfo.height - cropY,
      );

      // Crop and resize to 512x512
      const cropped = await ImageManipulator.manipulateAsync(
        photo.path,
        [
          {
            crop: {
              originX: cropX,
              originY: cropY,
              width: cropW,
              height: cropH,
            },
          },
          { resize: { width: 512, height: 512 } },
        ],
        { compress: 0.92, format: ImageManipulator.SaveFormat.JPEG },
      );

      // Create session ID
      const sessionId =
        (params.eyeSessionId as string) || `session_${Date.now()}`;
      const returnParams: any = { ...params, eyeSessionId: sessionId };
      if (eyeSide === "left") returnParams.leftEyeImage = cropped.uri;
      else returnParams.rightEyeImage = cropped.uri;

      // Return to home screen
      router.replace({ pathname: "/", params: returnParams });

      // Upload to server asynchronously (don't wait)
      (async () => {
        try {
          const fd = new FormData();
          fd.append("image", {
            uri: cropped.uri,
            name: `${eyeSide}.jpg`,
            type: "image/jpeg",
          } as any);
          fd.append("session_id", sessionId);
          fd.append("color_name", eyeSide);
          await axios.post(SAVE_FRAME_URL, fd, { timeout: 5000 });
          console.log("[Upload] Success");
        } catch (e) {
          console.log("[Upload] Failed:", e);
        }
      })();
    } catch (e) {
      console.error("[Capture] Error:", e);
      Alert.alert("Capture failed", "Please try again.");
    } finally {
      setLoading(false);
    }
  };

  const problemKey = getProblemKey(
    isEyeDetected,
    lightStatus,
    blurStatus,
    colorStatus,
    isCentered,
  );
  const instrText = VOICE[problemKey]?.[lang]?.text ?? "";

  // Error states
  if (assetError)
    return (
      <View style={s.center}>
        <Text style={s.permText}>Failed to load model.</Text>
      </View>
    );
  if (!hasPermission)
    return (
      <View style={s.center}>
        <ActivityIndicator color="#00c853" size="large" />
        <Text style={s.permText}>Requesting camera permission...</Text>
      </View>
    );
  if (!device)
    return (
      <View style={s.center}>
        <Text style={s.permText}>No camera device available.</Text>
      </View>
    );

  return (
    <View style={s.container}>
      {/* Camera Feed */}
      <Camera
        ref={cameraRef}
        style={StyleSheet.absoluteFill}
        device={device}
        isActive={true}
        photo={true}
        video={false}
        audio={false}
        enableZoomGesture={false}
        pixelFormat="yuv"
        frameProcessor={frameProcessor}
        onInitialized={() => console.log("[Camera] Initialized")}
        onError={(e) => console.error("[Camera Error]", e.message)}
      />

      {/* Model Loading Overlay */}
      {modelLoading && (
        <View style={s.modelOverlay}>
          <ActivityIndicator color="#00c853" size="large" />
          <Text style={s.modelText}>Loading model…</Text>
        </View>
      )}

      {/* Top Control Panel */}
      <View
        style={s.topPanel}
        onLayout={(e) => setTopPanelHeight(e.nativeEvent.layout.height)}
      >
        {/* Side Indicator */}
        <View
          style={[
            s.sideBadge,
            { backgroundColor: sideColor + "33", borderColor: sideColor },
          ]}
        >
          <Text style={[s.sideBadgeText, { color: sideColor }]}>
            👁 Capturing: {sideLabel}
          </Text>
        </View>

        {/* Language & Flip Controls */}
        <View style={s.controlRow}>
          <View style={s.radioGroup}>
            {(["en", "hi", "te"] as Lang[]).map((l, idx) => (
              <TouchableOpacity
                key={l}
                style={[
                  s.radioBtn,
                  idx === 0 && s.radioBtnFirst,
                  idx === 2 && s.radioBtnLast,
                  lang === l && s.radioBtnActive,
                ]}
                onPress={() => setLang(l)}
              >
                <View
                  style={[s.radioCircle, lang === l && s.radioCircleActive]}
                >
                  {lang === l && <View style={s.radioInner} />}
                </View>
                <Text style={[s.radioLabel, lang === l && s.radioLabelActive]}>
                  {l.toUpperCase()}
                </Text>
              </TouchableOpacity>
            ))}
          </View>
          <TouchableOpacity
            style={s.flipBtn}
            onPress={() => setFacing((f) => (f === "front" ? "back" : "front"))}
          >
            <Text style={s.flipLabel}>Flip</Text>
          </TouchableOpacity>
        </View>

        {/* Quality Indicators */}
        <View style={s.indicatorRow}>
          {[
            { label: "EYE", ok: isEyeDetected && isCentered },
            { label: "LIGHT", ok: lightStatus === "good" },
            { label: "BLUR", ok: blurStatus === "good" },
            { label: "COLOR", ok: colorStatus === "good" },
          ].map(({ label, ok }) => (
            <View key={label} style={s.indicator}>
              <Text style={s.indicatorLabel}>{label}</Text>
              <View
                style={[
                  s.indicatorBlock,
                  { backgroundColor: ok ? "#a8e6a3" : "#f4a97f" },
                ]}
              />
            </View>
          ))}
        </View>

        {/* Instruction Box */}
        <View
          style={[
            s.instrBox,
            { borderColor: allGood ? "#00e676" : "rgba(255,255,255,0.15)" },
          ]}
        >
          <Text style={[s.instrText, { color: allGood ? "#00e676" : "#fff" }]}>
            {instrText}
          </Text>
        </View>
      </View>

      {/* Camera Window with Guide */}
      <View style={s.cameraWindow}>
        <View
          style={[s.guide, { borderColor: allGood ? "#00ff66" : sideColor }]}
        />
      </View>

      {/* Capture Controls */}
      <View style={s.captureArea}>
        <TouchableOpacity
          style={[
            s.captureBtn,
            {
              backgroundColor: allGood ? "#00c853" : "#2a2a2a",
              borderColor: allGood ? "#00ff66" : "#444",
            },
          ]}
          onPress={captureEye}
          disabled={!allGood || loading}
        >
          {loading ? (
            <ActivityIndicator color="#fff" size="large" />
          ) : (
            <Text style={s.captureBtnText}>
              {allGood ? `CAPTURE ${eyeSide.toUpperCase()}` : "Waiting..."}
            </Text>
          )}
        </TouchableOpacity>
        <Text style={s.debugText}>
          Conf: {(confidence * 100).toFixed(0)}% | Bright: {brightness} | Blur:{" "}
          {blurScore} | {cctValue}K | Ctr: {isCentered ? "✅" : "❌"} | ⏱{" "}
          {lastFrameMs}ms
        </Text>
      </View>
    </View>
  );
}

const s = StyleSheet.create({
  container: { flex: 1, backgroundColor: "#000" },
  center: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    backgroundColor: "#000",
  },
  permText: {
    color: "#fff",
    fontSize: 16,
    marginBottom: 20,
    textAlign: "center",
    paddingHorizontal: 30,
  },
  modelOverlay: {
    ...StyleSheet.absoluteFill,
    backgroundColor: "rgba(0,0,0,0.75)",
    justifyContent: "center",
    alignItems: "center",
    zIndex: 99,
  },
  modelText: { color: "#fff", marginTop: 14, fontSize: 15, fontWeight: "600" },
  topPanel: {
    paddingTop: 54,
    paddingHorizontal: 12,
    paddingBottom: 10,
    backgroundColor: "rgba(0,0,0,0.80)",
    gap: 8,
    zIndex: 10,
  },
  sideBadge: {
    borderWidth: 1.5,
    borderRadius: 10,
    paddingVertical: 6,
    paddingHorizontal: 14,
    alignSelf: "center",
  },
  sideBadgeText: { fontWeight: "800", fontSize: 15 },
  controlRow: {
    flexDirection: "row",
    alignItems: "center",
    justifyContent: "space-between",
  },
  radioGroup: {
    flexDirection: "row",
    borderRadius: 10,
    overflow: "hidden",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.2)",
  },
  radioBtn: {
    flexDirection: "row",
    alignItems: "center",
    paddingVertical: 7,
    paddingHorizontal: 14,
    backgroundColor: "rgba(255,255,255,0.07)",
    gap: 6,
    borderRightWidth: 1,
    borderRightColor: "rgba(255,255,255,0.15)",
  },
  radioBtnFirst: { borderTopLeftRadius: 10, borderBottomLeftRadius: 10 },
  radioBtnLast: {
    borderTopRightRadius: 10,
    borderBottomRightRadius: 10,
    borderRightWidth: 0,
  },
  radioBtnActive: { backgroundColor: "rgba(255,215,0,0.18)" },
  radioCircle: {
    width: 16,
    height: 16,
    borderRadius: 8,
    borderWidth: 2,
    borderColor: "rgba(255,255,255,0.45)",
    justifyContent: "center",
    alignItems: "center",
  },
  radioCircleActive: { borderColor: "#FFD700" },
  radioInner: {
    width: 8,
    height: 8,
    borderRadius: 4,
    backgroundColor: "#FFD700",
  },
  radioLabel: {
    color: "rgba(255,255,255,0.6)",
    fontSize: 13,
    fontWeight: "700",
  },
  radioLabelActive: { color: "#FFD700" },
  flipBtn: {
    flexDirection: "row",
    alignItems: "center",
    paddingVertical: 7,
    paddingHorizontal: 14,
    borderRadius: 10,
    backgroundColor: "rgba(255,255,255,0.1)",
    borderWidth: 1,
    borderColor: "rgba(255,255,255,0.2)",
  },
  flipLabel: { color: "#fff", fontSize: 13, fontWeight: "600" },
  indicatorRow: {
    flexDirection: "row",
    justifyContent: "space-between",
    gap: 10,
  },
  indicator: { flex: 1, alignItems: "center" },
  indicatorLabel: { color: "#fff", fontSize: 15, fontWeight: "800" },
  indicatorBlock: { width: "100%", height: 26, borderRadius: 10, marginTop: 4 },
  instrBox: {
    borderWidth: 1,
    borderRadius: 12,
    paddingVertical: 12,
    paddingHorizontal: 14,
    backgroundColor: "rgba(255,255,255,0.06)",
  },
  instrText: { fontSize: 15, fontWeight: "700", textAlign: "center" },
  cameraWindow: { flex: 1, justifyContent: "center", alignItems: "center" },
  guide: {
    width: GUIDE_WIDTH,
    height: GUIDE_HEIGHT,
    borderWidth: 2,
    borderRadius: 20,
    borderStyle: "dashed",
  },
  captureArea: {
    paddingVertical: 20,
    alignItems: "center",
    gap: 10,
    backgroundColor: "rgba(0,0,0,0.65)",
  },
  captureBtn: {
    paddingVertical: 18,
    paddingHorizontal: 56,
    borderRadius: 80,
    borderWidth: 2,
    alignItems: "center",
    justifyContent: "center",
    minWidth: 200,
  },
  captureBtnText: { color: "#fff", fontSize: 20, fontWeight: "bold" },
  debugText: { color: "rgba(255,255,255,0.35)", fontSize: 10 },
});
