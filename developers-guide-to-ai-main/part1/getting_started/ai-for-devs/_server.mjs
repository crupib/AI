import express from "express";
import { Ollama } from "ollama";
import cors from "cors";

const app = express();

app.use(cors());
app.use(express.json());

const ollama = new Ollama();

// --------------------------------------------------
// Conversation history
// --------------------------------------------------

const conversation = [];

// --------------------------------------------------
// Ask AI
// --------------------------------------------------

app.post("/", async (request, response) => {
    response.type("text/plain");

    const body = request.body;

    // Make sure a question was supplied
    if (!body.question) {
        response.status(400).send("No question was provided.");
        return;
    }

    // Add the user's question to the conversation
    conversation.push({
        role: "user",
        content: body.question
    });

    try {
        // Send the entire conversation to Ollama
        const streamIterator = await ollama.chat({
            model: "gemma4:e4b",

            messages: conversation,

            stream: true,

            // Increase the context window
            options: {
                num_ctx: 32768
            }
        });

        let assistantResponse = "";

        // Stream the response back to the client
        for await (const chunk of streamIterator) {
            const text = chunk.message?.content || "";

            assistantResponse += text;

            response.write(text);
        }

        // Save the AI response to the conversation
        conversation.push({
            role: "assistant",
            content: assistantResponse
        });

        response.end();

    } catch (error) {
        console.error(error);

        response.status(500).send(
            "An error occurred while communicating with Ollama."
        );
    }
});

// --------------------------------------------------
// Start a new conversation
// --------------------------------------------------

app.post("/reset", (request, response) => {
    conversation.length = 0;

    response.json({
        message: "Conversation history cleared."
    });
});

// --------------------------------------------------
// Start server
// --------------------------------------------------

app.listen(8000, () => {
    console.log("Server is running on port 8000");
});
