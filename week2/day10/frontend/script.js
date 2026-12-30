// =============================================
// 1. API CONFIGURATION
// =============================================

// FastAPI must be running at this address.
// Change this URL when you deploy your backend.
const API_BASE_URL = "http://127.0.0.1:8000";
const CHAT_ENDPOINT = `${API_BASE_URL}/chat`;
const HEALTH_ENDPOINT = `${API_BASE_URL}/health`;

// Your FastAPI backend accepts at most 12 messages per request.
const MAX_HISTORY_MESSAGES = 12;


// =============================================
// 2. GET REFERENCES TO HTML ELEMENTS
// =============================================

const chatContainer = document.getElementById("chatContainer");
const welcomeScreen = document.getElementById("welcomeScreen");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");
const sendButton = document.getElementById("sendBtn");
const newChatButton = document.getElementById("newChatBtn");
const connectionStatus = document.getElementById("connectionStatus");
const statusText = document.getElementById("statusText");


// =============================================
// 3. CHAT STATE
// =============================================

// The conversation is stored in browser memory for now.
// Refreshing the page or starting a new chat clears it.
let messages = [];
let isLoading = false;


// =============================================
// 4. UPDATE BACKEND CONNECTION STATUS
// =============================================

async function checkBackend() {
    try {
        const response = await fetch(HEALTH_ENDPOINT);

        if (!response.ok) {
            throw new Error("Backend health check failed");
        }

        connectionStatus.classList.remove("offline");
        connectionStatus.classList.add("online");
        statusText.textContent = "Online";
    } catch (error) {
        connectionStatus.classList.remove("online");
        connectionStatus.classList.add("offline");
        statusText.textContent = "Backend offline";
        console.error("Could not reach FastAPI:", error);
    }
}


// =============================================
// 5. SCROLL TO THE LATEST MESSAGE
// =============================================

function scrollToBottom() {
    chatContainer.scrollTop = chatContainer.scrollHeight;
}


// =============================================
// 6. ADD A MESSAGE TO THE CHAT WINDOW
// =============================================

function addMessage(role, content) {
    const messageElement = document.createElement("article");
    messageElement.className = "message";

    if (role === "user") {
        messageElement.classList.add("user-message");
    }

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = role === "user" ? "U" : "✦";

    const messageBody = document.createElement("div");
    messageBody.className = "message-body";

    const messageName = document.createElement("div");
    messageName.className = "message-name";
    messageName.textContent = role === "user" ? "You" : "Naresh AI";

    const messageText = document.createElement("div");
    messageText.className = "message-content";

    // textContent displays text safely instead of interpreting it as HTML.
    messageText.textContent = content;

    messageBody.append(messageName, messageText);
    messageElement.append(avatar, messageBody);
    chatContainer.appendChild(messageElement);

    scrollToBottom();
}


// =============================================
// 7. SHOW AND REMOVE THE TYPING INDICATOR
// =============================================

function showTypingIndicator() {
    removeTypingIndicator();

    const typingElement = document.createElement("article");
    typingElement.className = "message";
    typingElement.id = "typingIndicator";
    typingElement.setAttribute("aria-label", "Naresh AI is responding");

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.setAttribute("aria-hidden", "true");
    avatar.textContent = "✦";

    const messageBody = document.createElement("div");
    messageBody.className = "message-body";

    const name = document.createElement("div");
    name.className = "message-name";
    name.textContent = "Naresh AI";

    const dots = document.createElement("div");
    dots.className = "typing-dots";

    for (let i = 0; i < 3; i += 1) {
        dots.appendChild(document.createElement("span"));
    }

    messageBody.append(name, dots);
    typingElement.append(avatar, messageBody);
    chatContainer.appendChild(typingElement);

    scrollToBottom();
}

function removeTypingIndicator() {
    const typingElement = document.getElementById("typingIndicator");

    if (typingElement) {
        typingElement.remove();
    }
}


// =============================================
// 8. PREPARE RECENT CONVERSATION HISTORY
// =============================================

function getRecentMessages() {
    const recentMessages = messages.slice(-MAX_HISTORY_MESSAGES);

    // The request must begin with a user message when older history
    // gets trimmed. Remove a leading assistant message if necessary.
    if (recentMessages.length > 0 && recentMessages[0].role === "assistant") {
        recentMessages.shift();
    }

    return recentMessages;
}


// =============================================
// 9. SEND A MESSAGE TO THE FASTAPI BACKEND
// =============================================

async function sendMessage(messageText) {
    const userMessage = messageText.trim();

    // Do not send empty messages or multiple requests at once.
    if (!userMessage || isLoading) {
        return;
    }

    // Hide the introductory screen after the first question.
    welcomeScreen.hidden = true;

    // Show the user's message and add it to conversation history.
    addMessage("user", userMessage);
    messages.push({ role: "user", content: userMessage });

    isLoading = true;
    sendButton.disabled = true;
    newChatButton.disabled = true;
    showTypingIndicator();

    try {
        const response = await fetch(CHAT_ENDPOINT, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                messages: getRecentMessages()
            })
        });

        // Convert an unsuccessful HTTP response into a useful error.
        if (!response.ok) {
            let errorMessage = `Request failed (${response.status})`;

            try {
                const errorData = await response.json();
                if (errorData.detail) {
                    errorMessage = errorData.detail;
                }
            } catch {
                // Keep the fallback error if the response is not JSON.
            }

            throw new Error(errorMessage);
        }

        const data = await response.json();

        if (typeof data.reply !== "string" || !data.reply.trim()) {
            throw new Error("The API returned an empty or invalid reply.");
        }

        // Save the assistant response for the next turn of conversation.
        messages.push({ role: "assistant", content: data.reply });

        removeTypingIndicator();
        addMessage("assistant", data.reply);
    } catch (error) {
        removeTypingIndicator();

        // Remove the failed user turn from history so it is not
        // accidentally submitted again as part of the next request.
        messages.pop();

        addMessage(
            "assistant",
            `Sorry, I couldn't get a response. ${error.message}\n\nCheck that your FastAPI backend is running and try again.`
        );

        console.error("Chat request failed:", error);
    } finally {
        isLoading = false;
        sendButton.disabled = false;
        newChatButton.disabled = false;
        messageInput.focus();
    }
}


// =============================================
// 10. HANDLE THE CHAT FORM
// =============================================

chatForm.addEventListener("submit", (event) => {
    event.preventDefault();

    const text = messageInput.value;

    if (!text.trim() || isLoading) {
        return;
    }

    messageInput.value = "";
    messageInput.style.height = "auto";

    sendMessage(text);
});


// =============================================
// 11. AUTO-RESIZE THE TEXTAREA
// =============================================

messageInput.addEventListener("input", () => {
    messageInput.style.height = "auto";
    messageInput.style.height = `${Math.min(messageInput.scrollHeight, 150)}px`;
});


// =============================================
// 12. ENTER TO SEND, SHIFT + ENTER FOR NEW LINE
// =============================================

messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
        event.preventDefault();
        chatForm.requestSubmit();
    }
});


// =============================================
// 13. START A NEW CONVERSATION
// =============================================

newChatButton.addEventListener("click", () => {
    if (isLoading) {
        return;
    }

    messages = [];

    // Remove all message elements, then show the welcome screen again.
    chatContainer.replaceChildren(welcomeScreen);
    welcomeScreen.hidden = false;

    messageInput.value = "";
    messageInput.style.height = "auto";
    messageInput.focus();
});


// =============================================
// 14. SUGGESTED QUESTION BUTTONS
// =============================================

document.querySelectorAll(".suggestion-card").forEach((button) => {
    button.addEventListener("click", () => {
        const question = button.dataset.question;

        if (question && !isLoading) {
            sendMessage(question);
        }
    });
});


// =============================================
// 15. INITIALIZE THE FRONTEND
// =============================================

checkBackend();
