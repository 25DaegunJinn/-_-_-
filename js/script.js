const fileInput = document.getElementById("fileInput");
const classifyButton = document.getElementById("classifyButton");
const removeButton = document.getElementById("removeImage");

fileInput.addEventListener("change",(event) => {
    const file = event.target.files[0];

    classifyButton.disabled = !file;
    removeButton.style.display = "flex";
    if (!file) return;
    imagePreview(file);
});

classifyButton.addEventListener("click",(event) => {
    const file = fileInput.files[0];

    if (!file) {
        alert("이미지를 먼저 선택하세요.");
        return;
    }

    imageClassification(file);
});

removeButton.addEventListener("click",(event) => {
    event.preventDefault();
    event.stopPropagation();

    removeImage();
})

async function imageClassification(file) {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/classification", {
        method: "POST",
        body: formData
    });

    const result = await response.json();
    alert(JSON.stringify(result));
}

async function imagePreview(file) {
    const reader = new FileReader();

    reader.onload = (e) => {
        preview.src = e.target.result;
        preview.style.display = "block";
        document.getElementById("uploadPlaceholder").style.display = "none";

        document.getElementById("fileName").textContent = file.name;
    };
    
    reader.readAsDataURL(file);
}

async function removeImage() {
    document.getElementById("uploadPlaceholder").style.display = "block";
    removeButton.style.display = "none";
    preview.src = "";
    preview.style.display = "none";
}