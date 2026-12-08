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

    const response = await fetch("/api/classify", {
        method: "POST",
        body: formData
    });

    const data = await response.json();
        
    document.getElementById("resultContent").hidden = true;
    document.getElementById("prediction").hidden = false;

    document.getElementById("predictedClass").textContent = data.class_name;

    const confidence = data.confidence * 100;

    document.getElementById("confidenceValue").textContent =
    `${confidence.toFixed(2)}%`;

    document.getElementById("confidenceBar").style.width =
    `${confidence}%`;
    
    const probabilityList = document.getElementById("probabilityList");

    probabilityList.innerHTML = "";

    data.probabilities
        .sort((a, b) => b.probability - a.probability)
        .forEach(item => {
            const percentage = item.probability * 100;

            const element = document.createElement("div");
            element.className = "probability-item";

            element.innerHTML = `
                <div class="probability-header">
                    <span>${item.class_name}</span>
                    <span>${percentage.toFixed(2)}%</span>
                </div>
                <div class="probability-bar">
                    <div style="width: ${percentage}%"></div>
                </div>
            `;

            probabilityList.appendChild(element);
        });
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
    document.getElementById("uploadPlaceholder").style.display = "";
    document.getElementById("fileName").textContent = "선택된 파일 없음";
    document.getElementById("resultContent").hidden = false;
    document.getElementById("prediction").hidden = true;
    removeButton.style.display = "none";
    preview.src = "";
    preview.style.display = "none";
}