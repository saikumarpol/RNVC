// const { getDefaultConfig } = require("expo/metro-config");

// const config = getDefaultConfig(__dirname);

// config.resolver.assetExts.push("onnx");

// module.exports = config;

const { getDefaultConfig } = require("expo/metro-config");

const config = getDefaultConfig(__dirname);

// Allow .onnx files to be bundled as assets
config.resolver.assetExts = [...config.resolver.assetExts, "onnx"];

module.exports = config;
