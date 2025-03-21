async function getAnswer() {
    const questionInput = document.getElementById("userQuestion");
    const responseArea = document.getElementById("responseArea");
    const chatArea = document.getElementById("chatBox");

    if (!questionInput) {
        console.error("❌ Error: userQuestion input field not found.");
        return;
    }

    const question = questionInput.value.trim(); // Get user input   

    // Clear input field
    questionInput.value = "";
    if (!question) {
        responseArea.innerHTML = "⚠️ Please enter a question.";
        return;
    }
    else{
        const userMessage = `<div class="message user-message">🧑‍⚕️ You: ${question}</div>`;
    chatArea.innerHTML += userMessage;
    }


    try {
        const response = await fetch("http://127.0.0.1:5000/ask-question/", {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
            },
            body: JSON.stringify({ question: question }),
        });

        const data =await response.json();

        if (response.ok) {
            chatArea.innerHTML += `<div class="message bot-message"> 🤖 Medibert: ${data.answer}</div>`;
        } else {
            responseArea.innerHTML = `❌ Error: ${data.message}`;
        }
    } catch (error) {
        responseArea.innerHTML = "❌ Server error. Check Flask logs.";
        console.error("Server Error:", error);
    }
    // Scroll to the bottom
    responseArea.scrollTop = responseArea.scrollHeight;
}