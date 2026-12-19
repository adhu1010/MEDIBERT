async function extractText() {
    const fileInput = document.getElementById("pdfUpload"); // Ensure this ID matches your HTML
    const uploadMessage = document.getElementById("uploadMessage");

    if (!fileInput || fileInput.files.length === 0) {
        uploadMessage.innerText = "Please select a PDF file.";
        return;
    }

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);

    try {
        const response = await fetch("/upload-pdf/", {
            method: "POST",
            body: formData
        });

        const data = await response.json();
        uploadMessage.innerText = data.message;

        if (data.status === "success") {
            if (data.text) {
                sessionStorage.setItem("medibert_context", data.text);
            }
            // Redirect to the QA page after successful upload
            window.location.href = "/qa";
        }
    } catch (error) {
        uploadMessage.innerText = "Error uploading file. Please try again.";
        console.error("Upload error:", error);
    }
}
