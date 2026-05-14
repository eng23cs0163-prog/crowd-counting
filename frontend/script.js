const dropZone = document.getElementById('drop-zone');
const fileInput = document.getElementById('file-input');
const uploadSection = document.querySelector('.upload-section');
const resultsSection = document.getElementById('results-section');
const loadingOverlay = document.getElementById('loading-overlay');

const originalImage = document.getElementById('original-image');
const heatmapImage = document.getElementById('heatmap-image');
const crowdCount = document.getElementById('crowd-count');
const resetBtn = document.getElementById('reset-btn');

// Prevent default drag behaviors
['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
  dropZone.addEventListener(eventName, preventDefaults, false);
  document.body.addEventListener(eventName, preventDefaults, false);
});

function preventDefaults(e) {
  e.preventDefault();
  e.stopPropagation();
}

// Highlight drop zone
['dragenter', 'dragover'].forEach(eventName => {
  dropZone.addEventListener(eventName, () => {
    dropZone.classList.add('drag-active');
  }, false);
});

['dragleave', 'drop'].forEach(eventName => {
  dropZone.addEventListener(eventName, () => {
    dropZone.classList.remove('drag-active');
  }, false);
});

// Handle drop
dropZone.addEventListener('drop', (e) => {
  const dt = e.dataTransfer;
  const files = dt.files;
  handleFiles(files);
});

// Handle input file selection
fileInput.addEventListener('change', function() {
  handleFiles(this.files);
});

// Reset
resetBtn.addEventListener('click', () => {
  resultsSection.classList.add('hidden');
  uploadSection.classList.remove('hidden');
  fileInput.value = '';
});

function handleFiles(files) {
  if (files.length === 0) return;
  const file = files[0];
  
  if (!file.type.startsWith('image/')) {
    alert('Please upload an image file (e.g., .jpg, .png)');
    return;
  }

  // Display original image
  const reader = new FileReader();
  reader.onload = (e) => {
    originalImage.src = e.target.result;
    
    // Switch UI
    uploadSection.classList.add('hidden');
    
    // Process the image via API
    processImage(file);
  }
  reader.readAsDataURL(file);
}

async function processImage(file) {
  loadingOverlay.classList.remove('hidden');

  const formData = new FormData();
  formData.append('file', file);

  try {
    // Attempt to hit the backend running locally
    const response = await fetch('http://127.0.0.1:8000/predict', {
      method: 'POST',
      body: formData
    });

    if (!response.ok) {
      throw new Error(`Server responded with ${response.status}`);
    }

    const data = await response.json();
    
    // data should look like { "count": 120, "heatmap_base64": "..." }
    animateValue(crowdCount, 0, data.count, 1500);
    heatmapImage.src = `data:image/jpeg;base64,${data.heatmap_base64}`;
    
    loadingOverlay.classList.add('hidden');
    resultsSection.classList.remove('hidden');
    
  } catch (error) {
    console.error('Error during processing:', error);
    loadingOverlay.classList.add('hidden');
    uploadSection.classList.remove('hidden');
    alert(`Error processing image. Please ensure the Python backend is running at http://127.0.0.1:8000. \nDetails: ${error.message}`);
  }
}

function animateValue(obj, start, end, duration) {
  let startTimestamp = null;
  const step = (timestamp) => {
    if (!startTimestamp) startTimestamp = timestamp;
    const progress = Math.min((timestamp - startTimestamp) / duration, 1);
    
    // Easing function for smoother animation
    const easeOutQuart = 1 - Math.pow(1 - progress, 4);
    
    obj.innerHTML = Math.floor(easeOutQuart * (end - start) + start);
    if (progress < 1) {
      window.requestAnimationFrame(step);
    } else {
      obj.innerHTML = end; // Ensure final exact value
    }
  };
  window.requestAnimationFrame(step);
}
