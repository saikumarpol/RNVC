// src/app/index.tsx
import { useRouter } from "expo-router";
import { StyleSheet, Text, TouchableOpacity, View } from "react-native";

export default function HomeScreen() {
  const router = useRouter();

  return (
    <View style={styles.container}>
      <Text style={styles.title}>Eye Capture App</Text>

      <TouchableOpacity
        style={styles.button}
        onPress={() => router.push("/eye-capture?eyeSide=left")}
      >
        <Text style={styles.buttonText}>📸 Capture LEFT Eye</Text>
      </TouchableOpacity>

      <TouchableOpacity
        style={styles.button}
        onPress={() => router.push("/eye-capture?eyeSide=right")}
      >
        <Text style={styles.buttonText}>📸 Capture RIGHT Eye</Text>
      </TouchableOpacity>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flex: 1,
    justifyContent: "center",
    alignItems: "center",
    backgroundColor: "#000",
    padding: 20,
  },
  title: {
    fontSize: 28,
    fontWeight: "bold",
    color: "#fff",
    marginBottom: 60,
  },
  button: {
    backgroundColor: "#00c853",
    paddingVertical: 18,
    paddingHorizontal: 40,
    borderRadius: 16,
    marginVertical: 12,
    width: "90%",
    alignItems: "center",
  },
  buttonText: {
    color: "#fff",
    fontSize: 18,
    fontWeight: "700",
  },
});
