const API = window.location.origin;
const fileInput = document.getElementById("pdfFile");
const upload = document.getElementById("uploadBtn");
const status = document.getElementById("uploadStatus");
const log = document.getElementById("chatBox");
const question = document.getElementById("questionInput");
const send = document.getElementById("sendBtn");
let topic = null;
let busy = false;

function updateControls() {
    upload.disabled = busy;
    question.disabled = send.disabled = busy || !topic;
}

function message(text, className) {
    const element = document.createElement("div");
    element.className = className;
    element.textContent = text;
    log.appendChild(element);
    log.scrollTop = log.scrollHeight;
    return element;
}

async function readResponse(response) {
    let data;
    try { data = await response.json(); }
    catch { throw new Error("The server returned an unreadable response."); }
    if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : "Please check your input.");
    }
    return data;
}

upload.addEventListener("click", async () => {
    const file = fileInput.files[0];
    if (!file) { status.textContent = "Please select a PDF first."; return; }
    busy = true;
    topic = null;
    updateControls();
    status.textContent = "Processing PDF and creating embeddings…";
    const form = new FormData();
    form.append("file", file);
    try {
        const data = await readResponse(await fetch(API + "/upload", { method: "POST", body: form }));
        topic = data.topicId;
        status.textContent = `Ready: ${data.filename || file.name} · ${data.pages} pages · ${data.chunks} chunks`;
        log.replaceChildren();
        message("Chapter ready. Ask a question about it.", "bot-message");
    } catch (error) {
        status.textContent = "Upload failed: " + error.message;
    } finally {
        busy = false;
        updateControls();
        if (topic) question.focus();
    }
});

async function sendQuestion() {
    const text = question.value.trim();
    if (!text || !topic || busy) return;
    busy = true;
    updateControls();
    question.value = "";
    message(text, "user-message");
    const reply = message("Thinking…", "bot-message");
    try {
        const data = await readResponse(await fetch(API + "/chat", {
            method: "POST", headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ topicId: topic, question: text })
        }));
        reply.textContent = data.answer;
        if (data.image && /^\/static\/images\/[a-zA-Z0-9_.-]+$/.test(data.image.url)) {
            const image = document.createElement("img");
            image.src = data.image.url;
            image.alt = data.image.title;
            reply.appendChild(image);
            const caption = document.createElement("small");
            caption.textContent = data.image.title;
            reply.appendChild(caption);
        }
        if (data.sources.length) {
            const source = document.createElement("small");
            const pages = [...new Set(data.sources.flatMap(s => s.pages))].sort((a, b) => a - b);
            source.textContent = "Sources: p. " + pages.join(", ");
            reply.appendChild(source);
            const details = document.createElement("details");
            const summary = document.createElement("summary");
            summary.textContent = "Show supporting excerpts";
            details.appendChild(summary);
            for (const item of data.sources) {
                const quote = document.createElement("p");
                const label = item.kind === "figure" ? "Figure note" : "Chapter excerpt";
                quote.textContent = `${label}, page ${item.pages.join(", ")}: ${item.quote}`;
                details.appendChild(quote);
            }
            reply.appendChild(details);
        }
    } catch (error) {
        reply.textContent = "Error: " + error.message;
    } finally {
        busy = false;
        updateControls();
        question.focus();
        log.scrollTop = log.scrollHeight;
    }
}
send.addEventListener("click", sendQuestion);
question.addEventListener("keydown", event => {
    if (event.key === "Enter") sendQuestion();
});
updateControls();
