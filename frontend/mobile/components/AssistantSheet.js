import { useEffect, useRef, useState } from "react";
import { ActivityIndicator, FlatList, KeyboardAvoidingView, Modal, Platform, Pressable, StyleSheet, Text, TextInput, View } from "react-native";

const SUGGESTIONS = ["What does confidence mean?", "How do I get a report?", "Can this diagnose me?"];

export function AssistantSheet({ visible, onClose, onSend }) {
  const [messages, setMessages] = useState([{ id: "welcome", role: "assistant", text: "I can explain DermAI, reports, model confidence, and follow-up priorities. I can’t diagnose a skin condition." }]);
  const [draft, setDraft] = useState("");
  const [busy, setBusy] = useState(false);
  const [notice, setNotice] = useState("");
  const [error, setError] = useState("");
  const listRef = useRef(null);

  useEffect(() => {
    if (visible) listRef.current?.scrollToEnd({ animated: true });
  }, [messages, visible]);

  async function send(value = draft) {
    const text = value.trim();
    if (!text || busy) return;
    setDraft(""); setError(""); setNotice(""); setBusy(true);
    setMessages((rows) => [...rows, { id: `${Date.now()}-user`, role: "user", text }]);
    try {
      const result = await onSend(text);
      setMessages((rows) => [...rows, { id: `${Date.now()}-assistant`, role: "assistant", text: result.reply || "I couldn't prepare an answer." }]);
      setNotice(result.mode === "ai" ? "AI app help is connected. Sensitive skin questions use guided answers." : "Guided answers · not a diagnosis");
    } catch (cause) { setError(cause.message || "The assistant could not be reached."); }
    finally { setBusy(false); }
  }

  return <Modal visible={visible} transparent animationType="slide" onRequestClose={onClose}>
    <View style={styles.scrim}>
      <Pressable style={StyleSheet.absoluteFill} onPress={onClose} accessibilityLabel="Close assistant" />
      <KeyboardAvoidingView style={styles.sheet} behavior={Platform.OS === "ios" ? "padding" : undefined}>
        <View style={styles.heading}><View style={styles.avatar}><Text style={styles.avatarText}>✧</Text></View><View style={styles.headingCopy}><Text style={styles.title}>DermAI Assistant</Text><Text style={styles.subtitle}>Guided help · not a diagnosis</Text></View><Pressable onPress={onClose} hitSlop={10}><Text style={styles.close}>×</Text></Pressable></View>
        <Text style={styles.privacy}>Text only. Don’t include your name, contact details, case details, or a photo. A configured AI provider receives message text.</Text>
        <FlatList ref={listRef} style={styles.messages} contentContainerStyle={styles.messageList} data={messages} keyExtractor={(item) => item.id} renderItem={({ item }) => <Text style={[styles.bubble, item.role === "user" && styles.userBubble]}>{item.text}</Text>} />
        {messages.length === 1 && <View style={styles.suggestions}>{SUGGESTIONS.map((item) => <Pressable key={item} style={styles.suggestion} onPress={() => send(item)}><Text style={styles.suggestionText}>{item}</Text></Pressable>)}</View>}
        {!!notice && <Text style={styles.notice}>{notice}</Text>}{!!error && <Text style={styles.error}>{error}</Text>}
        <View style={styles.form}><TextInput value={draft} onChangeText={setDraft} maxLength={1200} placeholder="Ask about DermAI…" style={styles.input} returnKeyType="send" onSubmitEditing={() => send()} accessibilityLabel="Message DermAI assistant" /><Pressable style={[styles.send, (!draft.trim() || busy) && styles.sendDisabled]} onPress={() => send()} disabled={!draft.trim() || busy}>{busy ? <ActivityIndicator color="#fff" /> : <Text style={styles.sendText}>Send</Text>}</Pressable></View>
      </KeyboardAvoidingView>
    </View>
  </Modal>;
}

const styles = StyleSheet.create({
  scrim: { flex: 1, justifyContent: "flex-end", backgroundColor: "rgba(5, 28, 35, .42)" },
  sheet: { maxHeight: "87%", minHeight: 470, borderTopLeftRadius: 24, borderTopRightRadius: 24, padding: 16, backgroundColor: "#fff" },
  heading: { flexDirection: "row", alignItems: "center", gap: 10, paddingBottom: 12, borderBottomWidth: 1, borderBottomColor: "#e0ebed" },
  avatar: { width: 40, height: 40, borderRadius: 20, alignItems: "center", justifyContent: "center", backgroundColor: "#087d70" },
  avatarText: { color: "#fff", fontSize: 23 }, headingCopy: { flex: 1 }, title: { color: "#122d3a", fontWeight: "800", fontSize: 16 }, subtitle: { color: "#63767c", fontSize: 11, marginTop: 2 }, close: { color: "#37545a", fontSize: 30, lineHeight: 32 },
  privacy: { color: "#62737a", fontSize: 10, lineHeight: 15, paddingVertical: 9 }, messages: { flexGrow: 0, flexShrink: 1, minHeight: 180 }, messageList: { gap: 9, paddingVertical: 8 }, bubble: { maxWidth: "88%", alignSelf: "flex-start", overflow: "hidden", borderRadius: 13, backgroundColor: "#edf3f5", color: "#293e46", padding: 11, fontSize: 12, lineHeight: 18 }, userBubble: { alignSelf: "flex-end", backgroundColor: "#087d70", color: "#fff" },
  suggestions: { flexDirection: "row", flexWrap: "wrap", gap: 7, paddingVertical: 8 }, suggestion: { borderColor: "#b9d9d8", borderWidth: 1, borderRadius: 16, paddingVertical: 7, paddingHorizontal: 10 }, suggestionText: { color: "#126960", fontSize: 10 }, notice: { color: "#697a80", fontSize: 10, paddingVertical: 5 }, error: { color: "#a23d34", fontSize: 11, paddingVertical: 5 }, form: { flexDirection: "row", alignItems: "center", gap: 8, borderTopWidth: 1, borderTopColor: "#e2eaed", paddingTop: 10 }, input: { minWidth: 0, flex: 1, borderWidth: 1, borderColor: "#d7e3e7", borderRadius: 12, paddingHorizontal: 12, paddingVertical: 10, color: "#173329", fontSize: 14 }, send: { minWidth: 62, height: 42, alignItems: "center", justifyContent: "center", borderRadius: 11, backgroundColor: "#087d70", paddingHorizontal: 12 }, sendDisabled: { opacity: 0.5 }, sendText: { color: "#fff", fontSize: 12, fontWeight: "750" },
});
