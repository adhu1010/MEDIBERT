function appendMessage(chatArea, className, text) {
    const div = document.createElement("div");
    div.className = `message ${className}`;
    div.textContent = text;
    chatArea.appendChild(div);
    chatArea.scrollTop = chatArea.scrollHeight;
}

async function getAnswer() {
    const questionInput = document.getElementById("userQuestion");
    const responseArea = document.getElementById("responseArea");
    const chatArea = document.getElementById("chatBox");

    if (!questionInput || !chatArea) {
        console.error("Error: required QA input or chat elements not found.");
        return;
    }

    const question = questionInput.value.trim();
    questionInput.value = "";
    if (responseArea) {
        responseArea.textContent = "";
    }

    if (!question) {
        if (responseArea) {
            responseArea.textContent = "Please enter a question.";
        }
        return;
    }

    appendMessage(chatArea, "user-message", `🧑‍⚕️ You: ${question}`);

    const context = sessionStorage.getItem("medibert_context") || "";

    try {
        const response = await fetch("/ask-question/", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ question: question, context: context }),
        });

        const data = await response.json();

        if (response.ok && data.status === "success") {
            appendMessage(chatArea, "bot-message", `🤖 MediBERT: ${data.answer}`);
        } else if (responseArea) {
            responseArea.textContent = `❌ Error: ${data.message || "Request failed."}`;
        }
    } catch (error) {
        if (responseArea) {
            responseArea.textContent = "❌ Server error. Check Flask logs.";
        }
        console.error("Server Error:", error);
    }
}