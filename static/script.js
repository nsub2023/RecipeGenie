function show(elementId) {
    document.getElementById(elementId).classList.remove('hidden');
}

function hide(elementId) {
    document.getElementById(elementId).classList.add('hidden');
}

function displayError(message) {
    const resultsDiv = document.getElementById('results');
    // Clear previous results and set the error message
    resultsDiv.innerHTML = `<h2>Error</h2><p class="error-message">${message}</p>`;
    show('results');
    hide('loading');
    // Ensure the image and main containers are cleared
    document.getElementById('uploadedImage').classList.add('hidden');
    document.getElementById('recipeCard').classList.add('hidden');
    document.getElementById('nonFoodWarning').classList.add('hidden');
}

function submitImage() {
    const fileInput = document.getElementById('imageUpload');
    const file = fileInput.files[0];

    if (!file) {
        alert("Please select an image file first.");
        return;
    }

    // --- UI State Reset/Update ---
    hide('results');
    document.getElementById('uploadedImage').classList.add('hidden');
    // Ensure both output cards are hidden before analysis
    document.getElementById('recipeCard').classList.add('hidden');
    document.getElementById('nonFoodWarning').classList.add('hidden');
    show('loading');

    // 1. Display the uploaded image preview locally
    const uploadedImage = document.getElementById('uploadedImage');
    uploadedImage.src = URL.createObjectURL(file);
    show('uploadedImage');

    // 2. Prepare Form Data (sends file binary data to FastAPI)
    const formData = new FormData();
    formData.append('file', file);

    // 3. Send to FastAPI backend
    fetch('/analyze_and_generate', {
        method: 'POST',
        body: formData,
    })
    .then(response => {
        if (!response.ok) {
            // Throw an error if the HTTP status is not OK (e.g., 400 or 500)
            return response.json().then(err => { throw new Error(err.error || err.detail || "Server failed to process image."); });
        }
        return response.json();
    })
    .then(data => {
        hide('loading');
        show('results');
        
        // Display BLIP-2's initial caption
        document.getElementById('captionOutput').textContent = data.caption;
        
        try {
            // 4. Parse the LLM's JSON output (which is passed as a string)
            // Use a regex to robustly find the JSON object, ignoring any LLM preamble/chatter
            const jsonMatch = data.llm_output.match(/\{[\s\S]*\}/);
            if (!jsonMatch) {
                throw new Error("Could not find valid JSON object in LLM response. LLM did not follow format.");
            }
            const llmOutput = JSON.parse(jsonMatch[0]);
            
            const isFood = llmOutput.Food;
            const reason = llmOutput.Reason;
            const recipeOutput = llmOutput.Recipe_Output;

            // 5. Update the "Is this edible?" status tag
            document.getElementById('isFood').textContent = isFood ? '✅ YES (Edible)' : '❌ NO (Non-Food)';
            document.getElementById('isFood').style.color = isFood ? '#10b981' : '#ef4444'; // Green/Red color coding
            
            // 6. Handle Recipe vs. Non-Food Output
            if (isFood) {
                document.getElementById('recipeOutput').textContent = recipeOutput;
                show('recipeCard');
                hide('nonFoodWarning');
            } else {
                document.getElementById('nonFoodReason').textContent = reason;
                show('nonFoodWarning');
                hide('recipeCard');
            }

        } catch (e) {
             // Catch JSON parsing errors or logical errors
             console.error("LLM Parsing/Logic Error:", e);
             displayError(`AI Logic Error: ${e.message}. Raw Output: ${data.llm_output}`);
        }
    })
    .catch(error => {
        // Catch network or custom errors from the fetch call
        displayError(`Request Failed: ${error.message}`);
    });
}