document.addEventListener('DOMContentLoaded', function () {
    // Global State
    let currentPredictionId = null;
    let chartModels = null;
    let chartDistribution = null;
    let chartActivity = null;
    let chartKeywords = null;

    // Element Selectors
    const navButtons = document.querySelectorAll('.nav-btn');
    const tabContents = document.querySelectorAll('.tab-content');
    const inputModeToggle = document.getElementById('input-mode-toggle');
    const textInputContainer = document.getElementById('text-input-container');
    const urlInputContainer = document.getElementById('url-input-container');
    const textModeLbl = document.getElementById('text-mode-lbl');
    const urlModeLbl = document.getElementById('url-mode-lbl');
    const btnPredict = document.getElementById('btn-predict');
    
    // Form Inputs
    const articleTitle = document.getElementById('article-title');
    const articleText = document.getElementById('article-text');
    const articleUrl = document.getElementById('article-url');
    
    // Results DOM
    const resultsPanel = document.getElementById('results-panel');
    const placeholderContent = resultsPanel.querySelector('.placeholder-content');
    const predictionResults = document.getElementById('prediction-results');
    const verdictValue = document.getElementById('verdict-value');
    const confidenceCircle = document.getElementById('confidence-circle');
    const percentVal = document.getElementById('percent-val');
    const explainPanel = document.getElementById('explain-panel');
    const highlightedTextBox = document.getElementById('highlighted-text-box');
    
    // Feedback
    const fbCorrect = document.getElementById('fb-correct');
    const fbIncorrect = document.getElementById('fb-incorrect');
    const fbButtonsDiv = document.querySelector('.feedback-buttons');
    const fbSuccessMsg = document.getElementById('feedback-success-msg');

    // Sidebar navigation
    navButtons.forEach(button => {
        button.addEventListener('click', () => {
            const tabId = button.getAttribute('data-tab');
            
            // Toggle buttons
            navButtons.forEach(btn => btn.classList.remove('active'));
            button.classList.add('active');
            
            // Toggle tabs
            tabContents.forEach(tab => tab.classList.remove('active'));
            document.getElementById(tabId).classList.add('active');
            
            // Load content depending on tab
            if (tabId === 'analytics-tab') {
                loadAnalytics();
            } else if (tabId === 'history-tab') {
                loadHistory();
            }
        });
    });

    // Toggle Input Mode (Text vs URL)
    inputModeToggle.addEventListener('change', function () {
        if (this.checked) {
            textInputContainer.classList.remove('active');
            urlInputContainer.classList.add('active');
            urlModeLbl.classList.add('active');
            textModeLbl.classList.remove('active');
        } else {
            urlInputContainer.classList.remove('active');
            textInputContainer.classList.add('active');
            textModeLbl.classList.add('active');
            urlModeLbl.classList.remove('active');
        }
    });

    // Predict Action
    btnPredict.addEventListener('click', function () {
        const isUrlMode = inputModeToggle.checked;
        let payload = {};

        if (isUrlMode) {
            const url = articleUrl.value.trim();
            if (!url) {
                alert('Please enter a valid news URL.');
                return;
            }
            payload = { url: url };
        } else {
            const title = articleTitle.value.trim();
            const text = articleText.value.trim();
            if (!text || text.split(/\s+/).length < 10) {
                alert('Please enter article text containing at least 10 words.');
                return;
            }
            payload = { title: title, text: text };
        }

        // Show Loading State
        btnPredict.disabled = true;
        btnPredict.querySelector('.btn-text').style.opacity = '0.5';
        btnPredict.querySelector('.spinner').classList.remove('hidden');

        fetch('/predict', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(payload)
        })
        .then(response => {
            if (!response.ok) {
                return response.json().then(err => { throw new Error(err.error || 'Server error'); });
            }
            return response.json();
        })
        .then(data => {
            currentPredictionId = data.id;
            
            // Hide placeholder & Show results
            placeholderContent.classList.add('hidden');
            predictionResults.classList.remove('hidden');
            explainPanel.classList.remove('hidden');
            
            // Update Verdict
            verdictValue.textContent = `${data.final.label.toUpperCase()} NEWS`;
            verdictValue.className = 'verdict-value'; // Reset classes
            
            let verdictColor = '#6366f1';
            if (data.final.label === 'Real') {
                verdictValue.classList.add('real');
                verdictColor = '#10b981';
            } else {
                verdictValue.classList.add('fake');
                verdictColor = '#ef4444';
            }
            
            // Update Consensus Gauge
            confidenceCircle.style.setProperty('--percent', data.final.confidence);
            confidenceCircle.style.setProperty('--circle-color', verdictColor);
            percentVal.textContent = `${data.final.confidence}%`;

            // Reset feedback widget
            fbButtonsDiv.classList.remove('hidden');
            fbSuccessMsg.classList.add('hidden');

            // Update Individual Cards
            updateModelCard('nb', data.predictions.nb, '#a855f7');
            updateModelCard('lr', data.predictions.lr, '#6366f1');
            updateModelCard('svm', data.predictions.svm, '#3b82f6');
            updateModelCard('lstm', data.predictions.lstm, '#06b6d4');
            updateModelCard('bert', data.predictions.bert, '#ec4899');

            // Render Highlights
            renderWordHighlights(data.title, data.text, data.word_impacts);
        })
        .catch(error => {
            console.error(error);
            alert(`Prediction failed: ${error.message}`);
        })
        .finally(() => {
            // Restore Button State
            btnPredict.disabled = false;
            btnPredict.querySelector('.btn-text').style.opacity = '1';
            btnPredict.querySelector('.spinner').classList.add('hidden');
        });
    });

    function updateModelCard(modelId, pred, color) {
        const card = document.getElementById(`card-${modelId}`);
        const label = document.getElementById(`${modelId}-label`);
        const progress = document.getElementById(`${modelId}-progress`);
        const conf = document.getElementById(`${modelId}-conf`);

        label.textContent = pred.label.toUpperCase();
        label.className = 'model-lbl-val';
        label.classList.add(pred.label.toLowerCase());

        const pct = Math.round(pred.confidence * 100);
        conf.textContent = `${pct}%`;
        
        progress.style.width = `${pct}%`;
        progress.style.setProperty('--model-color', color);
    }

    function renderWordHighlights(title, text, wordImpacts) {
        const fullText = title ? `${title}\n\n${text}` : text;
        
        // Tokenize text into words and whitespaces
        const chunks = fullText.split(/(\s+)/);
        
        const highlightedHtml = chunks.map(chunk => {
            // If it's whitespace, return it directly
            if (/^\s+$/.test(chunk)) return chunk;
            
            // Clean punctuation to check dictionary
            const cleanWord = chunk.replace(/[.,\/#!$%\^&\*;:{}=\-_`~()?"']/g, "").toLowerCase();
            
            if (wordImpacts.hasOwnProperty(cleanWord)) {
                const weight = wordImpacts[cleanWord];
                const cls = weight > 0 ? 'real-word' : 'fake-word';
                const sign = weight > 0 ? '+' : '';
                return `<span class="hl-word ${cls}" data-weight="Weight: ${sign}${weight.toFixed(3)}">${chunk}</span>`;
            }
            return chunk;
        }).join('');
        
        highlightedTextBox.innerHTML = highlightedHtml;
    }

    // Submit Feedback
    function submitFeedback(rating) {
        if (!currentPredictionId) return;

        fetch('/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: currentPredictionId, rating: rating })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                fbButtonsDiv.classList.add('hidden');
                fbSuccessMsg.classList.remove('hidden');
            }
        })
        .catch(error => {
            console.error('Error logging feedback:', error);
        });
    }

    fbCorrect.addEventListener('click', () => submitFeedback('correct'));
    fbIncorrect.addEventListener('click', () => submitFeedback('incorrect'));

    // Load Analytics Tab
    function loadAnalytics() {
        fetch('/analytics')
        .then(response => response.json())
        .then(data => {
            // Update Stat Values
            document.getElementById('stat-total').textContent = data.total;
            
            // Calculate accuracy from feedback
            const feedbackTotal = data.feedback.correct + data.feedback.incorrect;
            const accuracyVal = feedbackTotal > 0 ? Math.round((data.feedback.correct / feedbackTotal) * 100) : 0;
            document.getElementById('stat-precision').textContent = `${accuracyVal}%`;
            
            const totalRatio = data.ratio.real + data.ratio.fake;
            const fakeVal = totalRatio > 0 ? Math.round((data.ratio.fake / totalRatio) * 100) : 0;
            document.getElementById('stat-fake-percent').textContent = `${fakeVal}%`;

            // Draw/Update Charts
            renderCharts(data);
        })
        .catch(error => {
            console.error('Error loading analytics:', error);
        });
    }

    function renderCharts(data) {
        const chartOptions = {
            responsive: true,
            maintainAspectRatio: false,
            plugins: {
                legend: { labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans' } } }
            },
            scales: {
                x: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } },
                y: { grid: { color: 'rgba(255, 255, 255, 0.05)' }, ticks: { color: '#94a3b8' } }
            }
        };

        // 1. Model Comparisons Bar Chart
        if (chartModels) chartModels.destroy();
        const models = Object.keys(data.model_metrics);
        const accuracies = models.map(m => data.model_metrics[m].accuracy * 100);
        const f1s = models.map(m => data.model_metrics[m].f1 * 100);

        const ctxModels = document.getElementById('chart-models').getContext('2d');
        chartModels = new Chart(ctxModels, {
            type: 'bar',
            data: {
                labels: models,
                datasets: [
                    {
                        label: 'Accuracy (%)',
                        data: accuracies,
                        backgroundColor: 'rgba(99, 102, 241, 0.75)',
                        borderColor: '#6366f1',
                        borderWidth: 1,
                        borderRadius: 4
                    },
                    {
                        label: 'F1-Score (%)',
                        data: f1s,
                        backgroundColor: 'rgba(236, 72, 153, 0.75)',
                        borderColor: '#ec4899',
                        borderWidth: 1,
                        borderRadius: 4
                    }
                ]
            },
            options: {
                ...chartOptions,
                scales: {
                    ...chartOptions.scales,
                    y: {
                        ...chartOptions.scales.y,
                        min: 70,
                        max: 100
                    }
                }
            }
        });

        // 2. Real vs Fake Donut
        if (chartDistribution) chartDistribution.destroy();
        const ctxDist = document.getElementById('chart-distribution').getContext('2d');
        chartDistribution = new Chart(ctxDist, {
            type: 'doughnut',
            data: {
                labels: ['Real News', 'Fake News'],
                datasets: [{
                    data: [data.ratio.real, data.ratio.fake],
                    backgroundColor: ['rgba(16, 185, 129, 0.75)', 'rgba(239, 68, 68, 0.75)'],
                    borderColor: ['#10b981', '#ef4444'],
                    borderWidth: 1
                }]
            },
            options: {
                responsive: true,
                maintainAspectRatio: false,
                plugins: {
                    legend: {
                        position: 'bottom',
                        labels: { color: '#94a3b8', font: { family: 'Plus Jakarta Sans' } }
                    }
                }
            }
        });

        // 3. Prediction Activity Line Chart
        if (chartActivity) chartActivity.destroy();
        const dates = data.activity.map(a => a.date);
        const counts = data.activity.map(a => a.count);
        
        const ctxAct = document.getElementById('chart-activity').getContext('2d');
        chartActivity = new Chart(ctxAct, {
            type: 'line',
            data: {
                labels: dates,
                datasets: [{
                    label: 'Predictions',
                    data: counts,
                    fill: true,
                    backgroundColor: 'rgba(99, 102, 241, 0.1)',
                    borderColor: '#6366f1',
                    borderWidth: 2,
                    tension: 0.35,
                    pointBackgroundColor: '#6366f1',
                    pointHoverRadius: 6
                }]
            },
            options: chartOptions
        });

        // 4. Fake Keywords Horizontal Bar Chart
        if (chartKeywords) chartKeywords.destroy();
        const kws = data.top_keywords.map(k => k.keyword);
        const kwCounts = data.top_keywords.map(k => k.count);

        const ctxKws = document.getElementById('chart-keywords').getContext('2d');
        chartKeywords = new Chart(ctxKws, {
            type: 'bar',
            data: {
                labels: kws.length > 0 ? kws : ['None'],
                datasets: [{
                    label: 'Keyword Frequency',
                    data: kwCounts.length > 0 ? kwCounts : [0],
                    backgroundColor: 'rgba(239, 68, 68, 0.7)',
                    borderColor: '#ef4444',
                    borderWidth: 1,
                    borderRadius: 4
                }]
            },
            options: {
                ...chartOptions,
                indexAxis: 'y'
            }
        });
    }

    // Load History Tab
    function loadHistory() {
        const tableBody = document.getElementById('history-table-body');
        
        fetch('/history')
        .then(response => response.json())
        .then(data => {
            if (data.length === 0) {
                tableBody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--text-muted); padding: 30px;">No predictions recorded yet.</td></tr>`;
                return;
            }

            let html = '';
            data.forEach(row => {
                // Formatting URL
                let urlCell = '<span class="text-muted">-</span>';
                if (row.url) {
                    const domain = new URL(row.url).hostname.replace('www.', '');
                    urlCell = `<a href="${row.url}" target="_blank" class="history-url-link"><i class="fa-solid fa-arrow-up-right-from-square"></i> ${domain}</a>`;
                }

                // Formatting Verdict
                const verdictClass = row.final_label.toLowerCase();
                const verdictBadge = `<span class="badge-verdict ${verdictClass}">${row.final_label.toUpperCase()}</span>`;

                // Formatting Feedback
                let feedbackCell = '';
                if (row.feedback === 'correct') {
                    feedbackCell = `<span class="feedback-badge correct"><i class="fa-solid fa-circle-check"></i> Correct</span>`;
                } else if (row.feedback === 'incorrect') {
                    feedbackCell = `<span class="feedback-badge incorrect"><i class="fa-solid fa-circle-xmark"></i> Incorrect</span>`;
                } else {
                    feedbackCell = `
                        <div class="feedback-history-actions" data-id="${row.id}">
                            <button class="btn-history-fb rate-up" onclick="rateHistoryRow(${row.id}, 'correct')"><i class="fa-regular fa-thumbs-up"></i></button>
                            <button class="btn-history-fb rate-down" onclick="rateHistoryRow(${row.id}, 'incorrect')"><i class="fa-regular fa-thumbs-down"></i></button>
                        </div>
                    `;
                }

                // Model Spread Badges
                const spreadHtml = `
                    <div class="model-spread-badges">
                        <span class="badge-spread ${row.nb_label.toLowerCase()}">NB:${row.nb_label[0]}</span>
                        <span class="badge-spread ${row.lr_label.toLowerCase()}">LR:${row.lr_label[0]}</span>
                        <span class="badge-spread ${row.svm_label.toLowerCase()}">VM:${row.svm_label[0]}</span>
                        <span class="badge-spread ${row.lstm_label.toLowerCase()}">LS:${row.lstm_label[0]}</span>
                        <span class="badge-spread ${row.bert_label.toLowerCase()}">BT:${row.bert_label[0]}</span>
                    </div>
                `;

                html += `
                    <tr class="history-row-item">
                        <td style="white-space: nowrap; color: var(--text-muted);">${row.created_at}</td>
                        <td>
                            <div class="snippet-title">${row.title}</div>
                            <div class="snippet-text">${row.text}</div>
                        </td>
                        <td>${urlCell}</td>
                        <td>${verdictBadge}</td>
                        <td>${spreadHtml}</td>
                        <td>${feedbackCell}</td>
                    </tr>
                `;
            });

            tableBody.innerHTML = html;
        })
        .catch(error => {
            tableBody.innerHTML = `<tr><td colspan="6" style="text-align: center; color: var(--fake-red); padding: 30px;">Error loading logs: ${error.message}</td></tr>`;
        });
    }

    // Search History Table
    const historySearch = document.getElementById('history-search');
    historySearch.addEventListener('input', function() {
        const query = this.value.toLowerCase();
        const rows = document.querySelectorAll('.history-row-item');
        
        rows.forEach(row => {
            const title = row.querySelector('.snippet-title').textContent.toLowerCase();
            const text = row.querySelector('.snippet-text').textContent.toLowerCase();
            
            if (title.includes(query) || text.includes(query)) {
                row.style.display = '';
            } else {
                row.style.display = 'none';
            }
        });
    });

    // Clear History
    const btnClearHistory = document.getElementById('btn-clear-history');
    btnClearHistory.addEventListener('click', function() {
        if (!confirm('Are you sure you want to permanently clear all logs? This cannot be undone.')) {
            return;
        }

        fetch('/history/clear', { method: 'POST' })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                loadHistory();
            }
        })
        .catch(error => {
            alert('Failed to clear history: ' + error.message);
        });
    });

    // Global helper exposed to HTML for history rows click rating
    window.rateHistoryRow = function(id, rating) {
        fetch('/feedback', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ id: id, rating: rating })
        })
        .then(response => response.json())
        .then(data => {
            if (data.success) {
                loadHistory();
            }
        })
        .catch(error => {
            console.error('Error rating history item:', error);
        });
    };
});
