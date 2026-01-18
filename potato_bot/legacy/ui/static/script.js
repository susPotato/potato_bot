document.addEventListener('DOMContentLoaded', () => {
    // Chat elements
    const chatForm = document.getElementById('chat-form');
    const messageInput = document.getElementById('message-input');
    const chatMessages = document.getElementById('chat-messages');
    const chatWindow = document.getElementById('chat-window');
    const debugLog = document.getElementById('debug-log');
    const sttLog = document.getElementById('stt-log');
    const recIndicator = document.getElementById('rec-indicator');

    // Tab elements
    const tabBtns = document.querySelectorAll('.tab-btn');
    const tabContents = document.querySelectorAll('.tab-content');

    // Template management elements
    const templateSelect = document.getElementById('template-select');
    const loadTemplateBtn = document.getElementById('load-template-btn');
    const deleteTemplateBtn = document.getElementById('delete-template-btn');
    const templateNameInput = document.getElementById('template-name-input');
    const saveTemplateBtn = document.getElementById('save-template-btn');
    const resetBtn = document.getElementById('reset-btn');

    // Settings elements
    const audioDeviceSelect = document.getElementById('audio-device-select');
    const bypassLlmCheck = document.getElementById('bypass-llm-check');

    // Polling state
    let lastLogCount = 0;
    let lastChatCount = 0;

    // Initial load
    loadTemplates();
    loadSettings();
    // Start polling
    setInterval(pollUpdates, 1000); // Faster polling for STT responsiveness

    // --- Tabs Logic ---
    tabBtns.forEach(btn => {
        btn.addEventListener('click', () => {
            // Remove active from all
            tabBtns.forEach(b => b.classList.remove('active'));
            tabContents.forEach(c => c.style.display = 'none');

            // Add active to clicked
            btn.classList.add('active');
            const targetId = btn.getAttribute('data-target');
            document.getElementById(targetId).style.display = 'block';
        });
    });

    // --- Polling Function ---
    async function pollUpdates() {
        try {
            const response = await fetch('/updates');
            if (!response.ok) return;

            const data = await response.json();

            // Update Debug Log
            if (data.logs && data.logs.length > 0) {
                // Simple optimization: only update if different string representation or length
                // For now, just redraw to ensure sync
                updateDebugLog(data.logs);
            }

            // Update Chat History
            if (data.chat && data.chat.length !== lastChatCount) {
                updateChatHistory(data.chat);
                lastChatCount = data.chat.length;
            }

            // Update STT Log
            if (data.stt_logs) {
                updateSttLog(data.stt_logs);
            }

            // Update Rec Indicator
            if (data.is_speaking) {
                recIndicator.classList.add('active');
            } else {
                recIndicator.classList.remove('active');
            }

        } catch (error) {
            console.error('Polling error:', error);
        }
    }

    function updateChatHistory(chatHistory) {
        chatMessages.innerHTML = '';
        chatHistory.forEach(entry => {
            const cls = entry.speaker === 'User' ? 'user-message' : 'bot-message';
            appendMessage(entry.speaker, entry.message, cls, false); // false = don't scroll yet
        });
        chatWindow.scrollTop = chatWindow.scrollHeight;
    }

    chatForm.addEventListener('submit', async (e) => {
        e.preventDefault();
        const message = messageInput.value.trim();
        if (!message) return;

        // Optimistically append message (will be overwritten/deduped by poll eventually, but good for UI responsiveness)
        // appendMessage('You', message, 'user-message'); 
        // Actually, let's NOT append optimistically to avoid duplication with the poll, 
        // or we rely on the poll to show it. 
        // If we rely on poll, there is a 2s delay.
        // Let's append it, and rely on the fact that we redraw the whole chat on poll.

        messageInput.value = '';

        try {
            const response = await fetch('/chat', {
                method: 'POST',
                headers: {
                    'Content-Type': 'application/json',
                },
                body: JSON.stringify({ message: message }),
            });

            if (!response.ok) {
                throw new Error(`HTTP error! status: ${response.status}`);
            }

            // We don't need to handle response here because polling will pick it up
            // But for instant feedback we could.
            // Let's just wait for poll.

        } catch (error) {
            console.error('Error:', error);
            appendMessage('システム', '申し訳ありません、エラーが発生しました。', 'bot-message');
        }
    });

    function appendMessage(sender, message, messageClass, autoScroll = true) {
        const messageElement = document.createElement('div');
        messageElement.classList.add('message', messageClass);

        const senderElement = document.createElement('strong');
        senderElement.textContent = sender;

        const messageTextElement = document.createElement('div');
        messageTextElement.textContent = message;

        messageElement.appendChild(senderElement);
        messageElement.appendChild(messageTextElement);

        chatMessages.appendChild(messageElement);

        if (autoScroll) {
            chatWindow.scrollTop = chatWindow.scrollHeight;
        }
    }

    function updateDebugLog(logEntries) {
        debugLog.innerHTML = '';
        if (logEntries && Array.isArray(logEntries)) {
            // Reverse to show newest at top if preferred? 
            // Usually logs are top-down.
            logEntries.forEach(entry => {
                const p = document.createElement('p');
                p.textContent = entry;
                debugLog.appendChild(p);
            });
            // Auto scroll debug log to bottom
            debugLog.scrollTop = debugLog.scrollHeight;
        }
    }



    // --- Settings Management ---
    async function loadSettings() {
        try {
            const response = await fetch('/settings/devices');
            const data = await response.json();

            // Populate Devices
            audioDeviceSelect.innerHTML = '';
            data.devices.forEach(device => {
                const option = document.createElement('option');
                option.value = device.index;
                option.textContent = `[${device.index}] ${device.name}`;
                if (device.index === data.current_index) {
                    option.selected = true;
                }
                audioDeviceSelect.appendChild(option);
            });

            // We can't easily get the bypass state from this endpoint, 
            // relying on the poll would be better but for now let's assume default false 
            // OR add it to the devices endpoint (which I didn't do).
            // Let's add an event listener to update it.

        } catch (error) {
            console.error("Failed to load settings", error);
        }
    }

    audioDeviceSelect.addEventListener('change', updateBackendSettings);
    bypassLlmCheck.addEventListener('change', updateBackendSettings);

    async function updateBackendSettings() {
        const deviceIndex = audioDeviceSelect.value;
        const bypass = bypassLlmCheck.checked;

        try {
            const response = await fetch('/settings/update', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    device_index: deviceIndex,
                    bypass_llm: bypass
                }),
            });
            const result = await response.json();
            if (response.ok) {
                console.log("Settings updated:", result);
                // Updating UI state from result
                bypassLlmCheck.checked = result.bypass_llm;
            } else {
                alert("Settings update failed: " + result.error);
            }
        } catch (error) {
            console.error("Error updating settings:", error);
        }
    }

    // --- Template Management Functions ---

    async function loadTemplates() {
        try {
            const response = await fetch('/templates');
            const templates = await response.json();
            templateSelect.innerHTML = '';
            if (templates.length === 0) {
                const option = document.createElement('option');
                option.textContent = '保存されたテンプレートはありません';
                option.disabled = true;
                templateSelect.appendChild(option);
            } else {
                templates.forEach(name => {
                    const option = document.createElement('option');
                    option.value = name;
                    option.textContent = name;
                    templateSelect.appendChild(option);
                });
            }
        } catch (error) {
            console.error('Failed to load templates:', error);
        }
    }

    saveTemplateBtn.addEventListener('click', async () => {
        const name = templateNameInput.value.trim();
        if (!name) {
            alert('テンプレート名を入力してください。');
            return;
        }
        try {
            const response = await fetch('/templates/save', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name: name }),
            });
            const result = await response.json();
            if (response.ok) {
                alert(result.success);
                templateNameInput.value = '';
                loadTemplates();
            } else {
                throw new Error(result.error);
            }
        } catch (error) {
            alert(`テンプレートの保存中にエラーが発生しました: ${error.message}`);
        }
    });

    loadTemplateBtn.addEventListener('click', () => handleLoadReset('load'));
    resetBtn.addEventListener('click', () => handleLoadReset('reset'));

    async function handleLoadReset(action) {
        const selectedTemplate = templateSelect.value;
        if (!selectedTemplate || templateSelect.disabled) {
            alert('テンプレートが選択されていません。');
            return;
        }

        const confirmationText = action === 'reset'
            ? `現在のすべての進行状況を消去し、ボットの状態をテンプレート '${selectedTemplate}' にリセットします。よろしいですか？`
            : `テンプレート '${selectedTemplate}' を読み込みます。保存されていない現在の進行状況は失われます。よろしいですか？`;

        if (!confirm(confirmationText)) {
            return;
        }

        try {
            const response = await fetch('/templates/load', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name: selectedTemplate }),
            });
            const result = await response.json();
            if (response.ok) {
                alert(result.success);
                // Chat and logs will be cleared by the next poll if the backend clears them, 
                // but we can clear them here too.
                // Actually, my backend doesn't clear logs on template load currently.
                // It might be good to add a /clear_logs endpoint or just let them roll off.
            } else {
                throw new Error(result.error);
            }
        } catch (error) {
            alert(`テンプレートの読み込み中にエラーが発生しました: ${error.message}`);
        }
    }

    deleteTemplateBtn.addEventListener('click', async () => {
        const selectedTemplate = templateSelect.value;
        if (!selectedTemplate || templateSelect.disabled) {
            alert('テンプレートが選択されていません。');
            return;
        }
        if (!confirm(`テンプレート '${selectedTemplate}' を完全に削除してもよろしいですか？`)) {
            return;
        }
        try {
            const response = await fetch('/templates/delete', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name: selectedTemplate }),
            });
            const result = await response.json();
            if (response.ok) {
                alert(result.success);
                loadTemplates();
            } else {
                throw new Error(result.error);
            }
        } catch (error) {
            alert(`テンプレートの削除中にエラーが発生しました: ${error.message}`);
        }
    });

    function updateSttLog(logEntries) {
        sttLog.innerHTML = '';
        if (logEntries && Array.isArray(logEntries)) {
            logEntries.forEach(entry => {
                const p = document.createElement('p');
                p.textContent = entry;
                sttLog.appendChild(p);
            });
            sttLog.scrollTop = sttLog.scrollHeight;
        }
    }
});
