import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-react-native";
import { bundleResourceIO, decodeJpeg } from "@tensorflow/tfjs-react-native";
import * as ImagePicker from "expo-image-picker";
import React, { useEffect, useState } from "react";
import { Button, Image, ScrollView, StyleSheet, Text, View } from "react-native";

export default function Index() {
  const [isTfReady, setIsTfReady] = useState(false);
  const [model, setModel] = useState<tf.GraphModel | null>(null);
  const [imageUri, setImageUri] = useState<string | null>(null);
  const [keypoints, setKeypoints] = useState<any[] | null>(null);

  // โหลด TensorFlow + MoveNet
  useEffect(() => {
    const load = async () => {
      await tf.ready();

      const modelJson = require("../assets/models/model.json");
      const modelWeights = [require("../assets/models/group1-shard1of2.bin"),require("../assets/models/group1-shard2of2.bin")];

      const movenet = await tf.loadGraphModel(bundleResourceIO(modelJson, modelWeights));
      setModel(movenet);
      setIsTfReady(true);
    };

    load();
  }, []);

  // เลือกรูปภาพจากแกลเลอรี
  const pickImage = async () => {
    const result = await ImagePicker.launchImageLibraryAsync({
      mediaTypes: ImagePicker.MediaTypeOptions.Images,
      base64: true,
    });

    if (!result.canceled) {
      const asset = result.assets[0];
      setImageUri(asset.uri);

      if (model && asset.base64) {
        const imageTensor = preprocess(asset.base64); // preprocess to tensor
        await runPoseDetection(model, imageTensor); // pass tensor to detection
      }
    }
  };

  // แปลงรูปเป็น Tensor [1,192,192,3]
  const preprocess = (base64: string) => {
    const raw = tf.util.encodeString(base64, "base64").buffer;
    const rawUint8 = new Uint8Array(raw);
    let img = decodeJpeg(rawUint8); // [h,w,3]

    img = tf.image.resizeBilinear(img, [192, 192]); // ✅ ขนาดตรงกับ MoveNet Lightning
    img = img.div(255.0);
    return img.expandDims(0); // [1,192,192,3]
  };

  // Run MoveNet
  async function runPoseDetection(model: tf.GraphModel, imageTensor: tf.Tensor) {
    try {
      // ปรับ dtype ให้ตรงกับที่โมเดลต้องการ
      const inputTensor = imageTensor.toInt(); // แปลงเป็น int32

      // ถ้าโมเดลต้องการ float32 ให้ใช้ .toFloat() แทน
      // const inputTensor = imageTensor.toFloat();

      const predictions = await model.executeAsync({ input: inputTensor });

      // MoveNet Lightning returns [1, 1, 17, 3] (batch, person, keypoints, [y, x, score])
      // Extract keypoints
      let keypointsArr: any[] = [];
      if (Array.isArray(predictions)) {
        // Some models return an array, take the first output
        const kpTensor = predictions[0];
        keypointsArr = kpTensor.arraySync?.()[0][0] || [];
        kpTensor.dispose();
        predictions.forEach((t) => t.dispose && t.dispose());
      } else if (predictions) {
        keypointsArr = predictions.arraySync?.()[0][0] || [];
        predictions.dispose && predictions.dispose();
      }
      setKeypoints(keypointsArr);
      return keypointsArr;
    } catch (err) {
      console.error("Pose detection error:", err);
    }
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>MoveNet Pose Detection (Offline)</Text>

      {!isTfReady ? (
        <Text>Loading TensorFlow & MoveNet...</Text>
      ) : (
        <Button title="Upload Image" onPress={pickImage} />
      )}

      {imageUri && (
        <Image
          source={{ uri: imageUri }}
          style={{ width: 300, height: 300, marginTop: 20 }}
          resizeMode="contain"
        />
      )}

      {keypoints && (
        <View style={styles.resultBox}>
          <Text style={styles.resultTitle}>Keypoints:</Text>
          {keypoints.map((kp, idx) => (
            <Text key={idx} selectable>
              id={idx} → y={kp[0].toFixed(3)}, x={kp[1].toFixed(3)}, score={kp[2].toFixed(2)}
            </Text>
          ))}
        </View>
      )}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: {
    flexGrow: 1,
    alignItems: "center",
    justifyContent: "center",
    padding: 20,
  },
  title: {
    fontSize: 22,
    fontWeight: "bold",
    marginBottom: 20,
  },
  resultBox: {
    marginTop: 20,
    padding: 10,
    borderWidth: 1,
    borderColor: "#ccc",
    borderRadius: 10,
    width: "100%",
  },
  resultTitle: {
    fontWeight: "bold",
    marginBottom: 10,
  },
});
