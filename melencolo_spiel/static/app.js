/*RESPONSIVE MELENCOLO*/
// API base URL
const API_BASE_URL = window.location.origin;

const processButton = document.getElementById("processBtn");
const startButton = document.getElementById("startBtn");

const divButtons = document.getElementById("buttonContainer");
const divBtnProcess = document.getElementById("btnContainer_process");
const divBtnStart = document.getElementById("btnContainer_start");

const btnClear = document.getElementById("clearButton");
const btnSave = document.getElementById("saveButton");

const textButton = document.getElementById("textBtn");
const translateBtn = document.getElementById("translateBtn");
const tableBtn = document.getElementById("tableBtn");

const txt_area = document.getElementById("pseudoCanvas");
const translationEditor = document.getElementById("translationEditor");
const table = document.getElementById("table");

const hourGlass = document.getElementById("hourglass");

const sidebar = document.getElementById("sidebar");
const btnPlusMain = document.getElementById("add-root");
const treeEl = document.querySelector('#tree');

// Authentication elements
const authOverlay = document.getElementById("authOverlay");

const loginView = document.getElementById("loginView");
const registerView = document.getElementById("registerView");

const myGamesLink = document.getElementById("myGames");

const showRegisterButton = document.getElementById("showRegister");
const showLoginButton = document.getElementById("showLogin");

const authBackButton = document.getElementById("authBack");
const authBackRegisterButton = document.getElementById("authBackRegister");

const loginForm = document.getElementById("loginForm");
const registerForm = document.getElementById("registerForm");

const authMessage = document.getElementById("authMessage");

const dashboard = document.querySelector(".dashboard");

const authNavLink = document.getElementById("authNavLink");

const navLink = document.getElementById("navLink");

const playNavLink = document.getElementById("playNavLink");

// Store only the icon markup, without duplicating the ID
const hourGlassHTML = hourGlass.innerHTML.trim();
// Hide the original HTML element
hourGlass.style.display = "none";

const languageToggle = document.getElementById("languageToggle");
const languageDropdown = document.getElementById("languageDropdown");
const languagePairSelect = document.getElementById("languagePairSelect")

let input_txt = "";
let translation = "";

/* AUTHENTICATION STATE */
let authState = "checking";
let currentUser = null;

// Current learning session data 
let sessionGermanText = "";
let sessionEnglishText = "";
let sessionAlignedPairs = [];
let selectedGamePairs = [];

let gamesTreeLoaded = false;
let gamesTreeUserId = null;

// Currently selected destination in My Games
let selectedGameId = null;
let selectedTreeItem = null;

// Stores the complete database records for the loaded tree.
let savedGamesById = new Map();

// Stores the currently selected database record.
let selectedGameRecord = null;

/* ================================================================
LANGUAGE-PAIR SELECTION
================================================================ */

// Open / close the language menu
languageToggle.addEventListener("click", () => {
    const isOpen = !languageDropdown.hidden;

    languageDropdown.hidden = isOpen;
    languageToggle.setAttribute("aria-expanded", String(!isOpen));
});

// Close when clicking outside
document.addEventListener("click", (event) => {
    if (!event.target.closest(".language-menu")) {
        languageDropdown.hidden = true;
        languageToggle.setAttribute("aria-expanded", "false");
    }
});

// Close with Escape
document.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
        languageDropdown.hidden = true;
        languageToggle.setAttribute("aria-expanded", "false");
    }
});

// Load available language pairs from the backend
async function loadLanguagePairs() {
    try {
        const response = await fetch("/api/language-pairs");

        if (!response.ok) {
            throw new Error("Could not load available language pairs.");
        }

        const data = await response.json();

        languagePairSelect.replaceChildren();

        for (const pair of data.language_pairs) {
            const option = document.createElement("option");
            option.value = pair.id;
            option.textContent = pair.name;
            languagePairSelect.appendChild(option);
        }

        if (data.language_pairs.length === 0) {
            languagePairSelect.add(
                new Option("No languages available", "")
            );
            languagePairSelect.disabled = true;
        }

    } catch (error) {
        console.error("Language loading error:", error);

        languagePairSelect.replaceChildren(
            new Option("Could not load languages", "")
        );
        languagePairSelect.disabled = true;
    }
}

loadLanguagePairs();
/* ================================================================
PROCESS TEXT
================================================================ */

processButton.onclick = async () => {

    processButton.innerHTML =
        `<span class="material-symbols-outlined">${hourGlassHTML}</span>`;

    processButton.disabled = true;

    input_txt = txt_area.value;

    sessionGermanText = input_txt;

    sessionEnglishText = "";
    sessionAlignedPairs = [];
    selectedGamePairs = [];

    /*
        Clear previous table contents.
    */

    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");

    thead.innerHTML = "";
    tbody.innerHTML = "";

    const head_row = document.createElement("tr");

    head_row.innerHTML = `
        <th>keep</th>
        <th>Source</th>
        <th>Target</th>
    `;

    thead.appendChild(head_row);

    try {

        if (!languagePairSelect.value) {
            alert("Please select a language pair first.");
            return;
        }

        const res = await fetch("/align", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                text: input_txt,
                language_pair: languagePairSelect.value
            })
        });

        if (!res.ok) {
            throw new Error(`Server returned HTTP ${res.status}`);
        }

        const data = await res.json();

        /*
            API uses generic field names.
            Existing session/database format still uses de/en.
        */

        translation = data.target_text;

        sessionEnglishText = data.target_text;

        translationEditor.value = data.target_text;

        sessionAlignedPairs = data.pairs.map(pair => ({
            de: pair.source,
            en: pair.target
        }));

        console.log("API response:", data);

        /*
            Build alignment table.
        */

        sessionAlignedPairs.forEach((pair, index) => {

            const row = document.createElement("tr");

            row.innerHTML = `
                <td>
                    <input
                        type="checkbox"
                        data-index="${index}"
                        aria-label="Keep ${pair.de}"
                    >
                </td>

                <td></td>
                <td></td>
            `;

            const cells = row.querySelectorAll("td");

            cells[1].textContent = pair.de;
            cells[2].textContent = pair.en;

            const checkbox = row.querySelector(
                'input[type="checkbox"][data-index]'
            );

            checkbox.addEventListener(
                "change",
                synchronizeAlignmentData
            );

            const sourceCell = cells[1];
            const targetCell = cells[2];

            makeAlignmentCellEditable(sourceCell, index, "de");
            makeAlignmentCellEditable(targetCell, index, "en");

            tbody.appendChild(row);
        });

        hideItems();

        table.classList.remove("hide");
        table.classList.add("show-grid");

        divBtnStart.classList.remove("hide");
        divBtnStart.classList.add("show-grid");

        btnClear.classList.remove("hide");
        btnClear.classList.add("show-btn");

        btnSave.classList.remove("hide");
        btnSave.classList.add("show-btn");

    } catch (error) {

        console.error("Processing failed:", error);

        alert(
            "Unable to process the text.\n\n" +
            "Please check that the backend server is running."
        );

    } finally {

        processButton.innerHTML = "▶";
        processButton.disabled = false;
    }
};

/* ================================================================
   START GAME
   ================================================================ */

startButton.onclick = async () => {

    startButton.innerHTML =
        `<span class="material-symbols-outlined">${hourGlassHTML}</span>`;

    startButton.disabled = true;

    try {
        await launchGame();
    } finally {
        startButton.innerHTML = "▶";
        startButton.disabled = false;
        btnSave.classList.remove("hide");
        btnSave.classList.add("show-btn");
    }
};

playNavLink.addEventListener("click", async (event) => {

    event.preventDefault();

    await launchGame();

});

/* ================================================================
   SAVE OR UPDATE GAME SESSION
   ================================================================ */

btnSave.onclick = async () => {

    const accessToken = sessionStorage.getItem("access_token");

    if (!accessToken) {
        alert("Please log in before saving.");
        return;
    }

    if (!selectedGameId) {
        alert("Please select a destination in My Games first.");
        return;
    }

    if (!sessionGermanText || !sessionEnglishText) {
        alert("There is no complete translation to save.");
        return;
    }

    if (!sessionAlignedPairs.length) {
        alert("There are no word alignments to save.");
        return;
    }

    // Determine whether this is an empty destination
    // or an already populated game.
    const isExistingSession =
        selectedGameRecord &&
        selectedGameRecord.de !== null &&
        selectedGameRecord.en !== null &&
        Array.isArray(selectedGameRecord.aligned_pairs) &&
        Array.isArray(selectedGameRecord.game_pairs);

    // An empty destination requires at least one selected pair,
    // as required by the existing POST endpoint.
    if (!isExistingSession && !selectedGamePairs.length) {
        alert("Please select at least one vocabulary pair.");
        return;
    }

    const originalText = btnSave.innerHTML;

    btnSave.disabled = true;
    btnSave.innerHTML =
        `<span class="material-symbols-outlined">${hourGlassHTML}</span>`;

    try {

        const endpoint = isExistingSession
            ? `${API_BASE_URL}/api/games/${selectedGameId}/session`
            : `${API_BASE_URL}/api/games/${selectedGameId}/save-session`;

        const method = isExistingSession ? "PATCH" : "POST";

        const payload = {
            en: sessionEnglishText,
            aligned_pairs: sessionAlignedPairs,
            game_pairs: selectedGamePairs
        };

        // The original POST endpoint also requires the German text
        // and note field.
        if (!isExistingSession) {
            payload.de = sessionGermanText;
            payload.note = null;
        }

        const response = await fetch(endpoint, {
            method: method,

            headers: {
                "Content-Type": "application/json",
                "Authorization": `Bearer ${accessToken}`
            },

            body: JSON.stringify(payload)
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Unable to save the game session."
            );
        }

        if (data.status !== "ok" || !data.game) {
            throw new Error("Unexpected server response.");
        }

        // Update the frontend cache with the database record.
        const updatedGame = data.game;

        savedGamesById.set(
            Number(updatedGame.id),
            updatedGame
        );

        selectedGameRecord = updatedGame;

        // Keep the selected game ID synchronized.
        selectedGameId = Number(updatedGame.id);

        console.log(
            isExistingSession
                ? "Game session updated:"
                : "New game session saved:",
            updatedGame
        );

        alert(
            isExistingSession
                ? "Your corrections have been saved successfully!"
                : "Game session saved successfully!"
        );

    } catch (error) {

        console.error("Save operation failed:", error);

        alert(
            error.message || "Unable to save the game session."
        );

    } finally {

        btnSave.disabled = false;
        btnSave.innerHTML = originalText;

    }
};


/* ================================================================
   CLEAR BUTTON
   ================================================================ */

btnClear.onclick = () => {

    txt_area.value = "";
    txt_area.placeholder = "Paste text here..."

    input_txt = "";
    translation = "";

    table.querySelector("thead").innerHTML = "";
    table.querySelector("tbody").innerHTML = "";

    hideItems();

    txt_area.classList.remove("hide");
    txt_area.classList.add("show-grid");

    divBtnProcess.classList.remove("hide");
    divBtnProcess.classList.add("show-grid");


    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    txt_area.focus();

    resetGame();

};

/* ================================================================
   ORIGINAL TEXT BUTTON
   ================================================================ */

textButton.onclick = () => {

    hideItems();

    txt_area.value = input_txt;
    txt_area.classList.remove("hide");
    txt_area.classList.add("show-grid");

    divButtons.classList.remove("hide");
    divButtons.classList.add("show-grid");

    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    btnSave.classList.remove("hide");
    btnSave.classList.add("show-btn");
};

/* ================================================================
   TRANSLATION BUTTON
   ================================================================ */

translateBtn.onclick = () => {

    hideItems();

    translationEditor.value = sessionEnglishText;

    translationEditor.classList.remove("hide");
    translationEditor.classList.add("show-grid");

    divButtons.classList.remove("hide");
    divButtons.classList.add("show-grid");

    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    btnSave.classList.remove("hide");
    btnSave.classList.add("show-btn");
};

/* ================================================================
   TABLE BUTTON
   ================================================================ */

tableBtn.onclick = () => {

    hideItems();

    table.classList.remove("hide");
    table.classList.add("show-grid");

    divButtons.classList.remove("hide");
    divButtons.classList.add("show-grid");

    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    btnSave.classList.remove("hide");
    btnSave.classList.add("show-btn");
};

/* ================================================================
   EDIT ALIGNMENT CELL
   ================================================================ */
function makeAlignmentCellEditable(cell, index, language) {

    cell.title = "Click to edit";
    cell.style.cursor = "text";

    cell.addEventListener("click", () => {

        if (cell.querySelector("input")) return;

        const originalValue = sessionAlignedPairs[index][language] ?? "";

        const editor = document.createElement("input");
        editor.type = "text";
        editor.value = originalValue;
        editor.className = "alignment-editor";

        cell.replaceChildren(editor);

        editor.focus();
        editor.select();

        let finished = false;

        function finishEditing(saveChanges) {

            if (finished) return;
            finished = true;

            const newValue = editor.value.trim();

            if (saveChanges) {
                sessionAlignedPairs[index][language] = newValue;
                cell.textContent = newValue;

                synchronizeAlignmentData();

            } else {
                cell.textContent = originalValue;
            }
        }

        editor.addEventListener("keydown", (event) => {

            if (event.key === "Enter") {
                event.preventDefault();
                finishEditing(true);
            }

            if (event.key === "Escape") {
                event.preventDefault();
                finishEditing(false);
            }
        });

        editor.addEventListener("blur", () => {
            finishEditing(true);
        });
    });
}

/* ================================================================
   SYNCHRONIZE ALIGNMENTS AND SELECTED VOCABULARY
   ================================================================ */
function synchronizeAlignmentData() {

    const rows = table.querySelectorAll("tbody tr");

    const updatedPairs = [];
    const updatedSelectedPairs = [];

    rows.forEach((row, index) => {

        const checkbox = row.querySelector(
            'input[type="checkbox"][data-index]'
        );

        const cells = row.querySelectorAll(":scope > td");

        if (!checkbox || cells.length < 3) return;

        const pair = {
            de: cells[1].textContent.trim(),
            en: cells[2].textContent.trim()
        };

        // Every table row belongs to the alignment collection.
        updatedPairs.push(pair);

        // Only checked rows belong to the selected vocabulary.
        if (checkbox.checked) {
            updatedSelectedPairs.push({ ...pair });
        }
    });

    sessionAlignedPairs = updatedPairs;
    selectedGamePairs = updatedSelectedPairs;
}

/* ================================================================
   INITIAL STATE
   ================================================================ */

document.addEventListener("DOMContentLoaded", () => {

    hideItems();

    txt_area.value = "";
    txt_area.placeholder = "Paste text here..."
    txt_area.classList.remove("hide");
    txt_area.classList.add("show-grid");
    txt_area.focus();

    divBtnProcess.classList.remove("hide");
    divBtnProcess.classList.add("show-grid");

    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    resetGame();

});

/* ================================================================
   SIDEBAR
   ================================================================ */
btnPlusMain.addEventListener("click", () => {
    // Avoid creating multiple unfinished root inputs
    if (treeEl.querySelector(".root-editor")) {
        treeEl.querySelector(".root-editor input").focus();
        return;
    }

    createRootEditor(null);
});
function createRootEditor(parentItem) {
    const item = document.createElement("div");
    item.className = "tree-item row-editor";

    if (parentItem === null) {
        item.dataset.parentID = 0;
    }
    else {
        item.dataset.parentID = Number(parentItem.dataset.parentID) + 1;
    };

    // Hierarchy level is purely visual.
    const level = parentItem
        ? Number(parentItem.dataset.level) + 1
        : 0;

    // Actual database parent ID.
    const parentId = parentItem
        ? parentItem.dataset.dbId || null
        : null;

    item.dataset.level = level;
    item.dataset.parentId = parentId ?? "";

    const input = document.createElement("input");
    input.type = "text";
    input.placeholder = "Enter section name...";
    input.setAttribute("aria-label", "New section name");

    const row = document.createElement("div");
    row.className = "tree-row";

    const children = document.createElement("div");
    children.className = "tree-children";

    item.append(input);

    // Insert at the top of the selected hierarchy.
    if (parentItem === null) {
        treeEl.append(item);
    } else {
        const parentChildren = parentItem.querySelector(
            ":scope > .tree-children"
        );
        parentChildren.append(item);
    }

    input.focus();

    let finished = false;



    function finishEditing() {
        if (finished) return;

        const label = input.value.trim();

        if (!label) {
            item.remove();
            return;
        }

        finished = true;

        // Tree item button
        const rowButton = document.createElement("button");
        rowButton.type = "button";
        rowButton.className = "root-section-button";

        const toggle = addAccordionToggle(item, children);

        const title = document.createElement("span");
        title.className = "root-section-title";
        title.textContent = label;

        // Add subsection button
        const addSubsection = document.createElement("button");
        addSubsection.type = "button";
        addSubsection.className = "add-subsection";
        //addSubsection.textContent = "+";
        addSubsection.title = "Add subsection";
        addSubsection.setAttribute("aria-label", "Add subsection");

        const addIcon = document.createElement("span");
        addIcon.className = "material-symbols-outlined";
        addIcon.textContent = "add";
        addSubsection.appendChild(addIcon);

        // Small save button
        const saveButton = document.createElement("button");
        saveButton.type = "button";
        saveButton.className = "save-section";
        //saveButton.textContent = "💾";
        saveButton.title = "Save section";
        saveButton.setAttribute("aria-label", "Save section");

        const saveIcon = document.createElement("span");
        saveIcon.className = "material-symbols-outlined";
        saveIcon.textContent = "save";
        saveButton.appendChild(saveIcon);

        const deleteButton = document.createElement("button");
        deleteButton.type = "button";
        deleteButton.className = "delete-section";
        //deleteButton.textContent = "🗑";
        deleteButton.title = "Delete section";
        deleteButton.setAttribute("aria-label", "Delete section");

        const deleteIcon = document.createElement("span");
        deleteIcon.className = "material-symbols-outlined";
        deleteIcon.textContent = "delete";
        deleteButton.appendChild(deleteIcon);

        rowButton.appendChild(title);
        row.replaceChildren(
            rowButton,
            toggle,
            addSubsection,
            saveButton,
            deleteButton
        );

        rowButton.addEventListener("click", () => {
            selectTreeItem(item);
        });

        item.classList.remove("row-editor");
        item.replaceChildren(row, children);

        // Add child section
        addSubsection.addEventListener("click", () => {
            createRootEditor(item);
        });

        // Save empty tree record to database
        saveButton.addEventListener("click", async () => {
            if (item.dataset.dbId) {
                console.log("Already saved:", item.dataset.dbId);
                return;
            }

            const accessToken = sessionStorage.getItem("access_token");

            if (!accessToken) {
                alert("Please log in before saving a tree item.");
                return;
            }

            // Parent must exist in the database first.
            if (parentItem && !parentItem.dataset.dbId) {
                alert("Please save the parent section first.");
                return;
            }

            // Calculate sibling sort order.
            const siblings = Array.from(item.parentElement.children)
                .filter(child =>
                    child.classList.contains("tree-item") &&
                    !child.classList.contains("row-editor")
                );

            const sortOrder = siblings.indexOf(item);

            saveButton.disabled = true;
            saveIcon.textContent = "hourglass_pause";
            saveButton.appendChild(saveIcon);


            try {
                const response = await fetch(
                    `${API_BASE_URL}/api/games/tree-item`,
                    {
                        method: "POST",
                        headers: {
                            "Content-Type": "application/json",
                            "Authorization": `Bearer ${accessToken}`
                        },
                        body: JSON.stringify({
                            title: label,
                            parent_id: parentItem
                                ? Number(parentItem.dataset.dbId)
                                : null,
                            sort_order: sortOrder
                        })
                    }
                );

                const data = await response.json();

                if (!response.ok) {
                    throw new Error(
                        data.detail || "Unable to save tree item."
                    );
                }

                // Store the permanent database identity.
                item.dataset.dbId = data.id;
                item.dataset.parentId = parentItem
                    ? parentItem.dataset.dbId
                    : "";
                item.dataset.sortOrder = sortOrder;

                // Add the newly created record to the local cache.
                savedGamesById.set(
                    Number(data.id),
                    data
                );

                saveIcon.textContent = "bookmark_added";
                saveButton.appendChild(saveIcon);
                saveButton.title = "Saved";
                saveButton.disabled = true;

            } catch (error) {
                console.error("Tree item save failed:", error);

                alert(error.message || "Unable to save tree item.");

                saveButton.disabled = false;
                saveIcon.textContent = "save";
                saveButton.appendChild(saveIcon);

            }
        });

        deleteButton.addEventListener("click", (event) => {
            event.stopPropagation();

            if (item.dataset.dbId) {
                deleteTreeItem(item, deleteIcon);
            } else {
                item.remove();
            }
        });
    }

    input.addEventListener("keydown", event => {
        if (event.key === "Enter") {
            event.preventDefault();
            finishEditing();
        }

        if (event.key === "Escape") {
            item.remove();
        }
    });

    input.addEventListener("blur", finishEditing);
}
function selectTreeItem(item) {

     // Root sections are organizational containers.
     if (item.dataset.parentId === "") {
         alert("Root sections cannot contain game sessions. \nPlease select a subsection.");
        return;
    }

    // The item must have a database ID.
    if (!item.dataset.dbId) {
        alert("Please save this tree item first.");
        return;
    }

    const gameId = Number(item.dataset.dbId);

    // Retrieve the complete record from our Map.
    const game = savedGamesById.get(gameId);

    if (!game) {
        console.error("Game record not found:", gameId);
        alert("Unable to retrieve this game record. Please reload My Games.");
        return;
    }

    // Update selection highlight.
    if (selectedTreeItem) {
        selectedTreeItem.classList.remove("is-selected");
    }

    selectedTreeItem = item;
    selectedGameId = gameId;
    selectedGameRecord = game;

    item.classList.add("is-selected");

    // Determine whether this item contains a saved session.
    const hasSavedSession =
        game.de !== null &&
        game.en !== null &&
        Array.isArray(game.aligned_pairs) &&
        Array.isArray(game.game_pairs);

    if (hasSavedSession) {

        restoreSavedSession(game);

    } else {

        console.log("EMPTY GAME DESTINATION SELECTED:", gameId);

    }
}
function addAccordionToggle(item, children) {
    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "tree-toggle";
    //toggle.textContent = "▼";
    toggle.title = "Collapse section";
    toggle.setAttribute("aria-label", "Collapse section");
    toggle.setAttribute("aria-expanded", "true");

    const toggleIcon = document.createElement("span");
    toggleIcon.className = "material-symbols-outlined";
    toggleIcon.textContent = "keyboard_arrow_up";
    toggle.appendChild(toggleIcon);

    toggle.addEventListener("click", (event) => {
        event.stopPropagation();

        const isCollapsed = children.hidden;

        children.hidden = !isCollapsed;
        //toggle.textContent = isCollapsed ? "▼" : "▶";
        toggleIcon.textContent = isCollapsed ? "keyboard_arrow_up" : "keyboard_arrow_right";
        toggle.appendChild(toggleIcon);
        toggle.title = isCollapsed ? "Collapse section" : "Expand section";
        toggle.setAttribute("aria-expanded", String(isCollapsed));
    });

    return toggle;
}
function renderSavedTreeItem(game, parentItem = null) {

    const item = document.createElement("div");
    item.className = "tree-item";

    // Restore database identity and hierarchy.
    const level = parentItem
        ? Number(parentItem.dataset.level) + 1
        : 0;

    item.dataset.dbId = game.id;
    item.dataset.parentId = game.parent_id ?? "";
    item.dataset.level = level;
    item.dataset.sortOrder = game.sort_order;

    // Child container must exist before creating the toggle.
    const children = document.createElement("div");
    children.className = "tree-children";

    const toggle = addAccordionToggle(item, children);

    // Tree row
    const row = document.createElement("div");
    row.className = "tree-row";

    const rowButton = document.createElement("button");
    rowButton.type = "button";
    rowButton.className = "root-section-button";

    const title = document.createElement("span");
    title.className = "root-section-title";
    title.textContent = game.title;

    const levelLabel = document.createElement("span");
    levelLabel.className = "parent-id";
    levelLabel.textContent = `Level: ${level}`;

    rowButton.append(title);

    // Add subsection button
    const addSubsection = document.createElement("button");
    addSubsection.type = "button";
    addSubsection.className = "add-subsection";
    //addSubsection.textContent = "+";
    addSubsection.title = "Add subsection";
    addSubsection.setAttribute("aria-label", "Add subsection");

    const addIcon = document.createElement("span");
    addIcon.className = "material-symbols-outlined";
    addIcon.textContent = "add";
    addSubsection.appendChild(addIcon);

    // Already-saved database item
    const saveButton = document.createElement("button");
    saveButton.type = "button";
    saveButton.className = "save-section";
    //saveButton.textContent = "✓";
    saveButton.title = "Already saved";
    saveButton.setAttribute("aria-label", "Already saved");
    saveButton.disabled = true;

    const saveIcon = document.createElement("span");
    saveIcon.className = "material-symbols-outlined";
    saveIcon.textContent = "bookmark_added";
    saveButton.appendChild(saveIcon);

    const deleteButton = document.createElement("button");
    deleteButton.type = "button";
    deleteButton.className = "delete-section";
    //deleteButton.textContent = "🗑";
    deleteButton.title = "Delete section";
    deleteButton.setAttribute("aria-label", "Delete section");

    const deleteIcon = document.createElement("span");
    deleteIcon.className = "material-symbols-outlined";
    deleteIcon.textContent = "delete";
    deleteButton.appendChild(deleteIcon);

    row.replaceChildren(
        rowButton,
        toggle,
        addSubsection,
        saveButton,
        deleteButton
    );

    item.replaceChildren(row, children);

    // Select this item as a session destination.
    rowButton.addEventListener("click", () => {
        selectTreeItem(item);
    });

    // Create a new child under this item.
    addSubsection.addEventListener("click", () => {
        createRootEditor(item);
    });

    deleteButton.addEventListener("click", (event) => {
        event.stopPropagation();
        deleteTreeItem(item, deleteIcon);
    });

    // Insert into the correct hierarchy.
    if (parentItem === null) {
        treeEl.append(item);
    } else {
        const parentChildren = parentItem.querySelector(
            ":scope > .tree-children"
        );

        parentChildren.append(item);
    }

    return item;
}

async function loadSavedGamesTree() {

    const accessToken = sessionStorage.getItem("access_token");

    if (!accessToken || !currentUser) {
        return false;
    }

    // Only fetch if the current user's tree isn't already loaded.
    if (
        gamesTreeLoaded &&
        gamesTreeUserId === currentUser?.id
    ) {
        return true;
    }

    try {

        const response = await fetch(
            `${API_BASE_URL}/api/games/tree`,
            {
                method: "GET",
                headers: {
                    "Authorization": `Bearer ${accessToken}`
                }
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(
                data.detail || "Unable to load saved games."
            );
        }

        if (data.status !== "ok") {
            throw new Error("Invalid tree response.");
        }

        const games = data.games || [];

        // Preserve complete database records for later session loading.
        savedGamesById = new Map(
            games.map(game => [Number(game.id), game])
        );

        // Clear the existing tree before rebuilding it.
        treeEl.replaceChildren();

        // Reset the current selection.
        selectedGameId = null;
        selectedTreeItem = null;

        // Sort by sibling order, then by database ID.
        games.sort((a, b) =>
            a.sort_order - b.sort_order || a.id - b.id
        );

        // First pass: create all tree elements.
        const itemMap = new Map();

        games.forEach(game => {
            const item = renderSavedTreeItem(game, null);
            itemMap.set(Number(game.id), item);
        });

        // Second pass: put every non-root item under its parent.
        games.forEach(game => {

            if (game.parent_id === null) {
                return;
            }

            const item = itemMap.get(Number(game.id));
            const parentItem = itemMap.get(Number(game.parent_id));

            if (!parentItem) {
                console.warn(
                    "Missing parent for tree item:",
                    game
                );
                return;
            }

            const parentChildren = parentItem.querySelector(
                ":scope > .tree-children"
            );

            parentChildren.append(item);
        });

        gamesTreeLoaded = true;
        gamesTreeUserId = currentUser.id;

        return true;

    } catch (error) {

        console.error("Tree loading failed:", error);

        alert(
            "Unable to load your saved games.\n\n" +
            error.message
        );

        return false;

    }
}
function restoreSavedSession(game) {

    const thead = table.querySelector("thead");
    const tbody = table.querySelector("tbody");

    // 1. Restore the original text and translation.
    sessionGermanText = game.de;
    sessionEnglishText = game.en;

    // Keep compatibility with the existing application variables.
    input_txt = game.de;
    translation = game.en;
    translationEditor.value = game.en ?? "";

    // 2. Restore all aligned pairs.
    sessionAlignedPairs = game.aligned_pairs || [];

    // 3. Restore the vocabulary selected for the game.
    selectedGamePairs = game.game_pairs || [];

    // Build a lookup of the selected German-English pairs.
    const selectedPairKeys = new Set(
        selectedGamePairs.map(pair =>
            JSON.stringify([pair.de, pair.en])
        )
    );

    // 4. Clear the old table.
    tbody.replaceChildren();

    // 5. Rebuild the table from the original alignments.
    sessionAlignedPairs.forEach((pair, index) => {

        const row = document.createElement("tr");

        const checkboxCell = document.createElement("td");
        const checkbox = document.createElement("input");

        checkbox.type = "checkbox";
        checkbox.dataset.index = index;
        checkbox.setAttribute(
            "aria-label",
            `Keep ${pair.de}`
        );

        // Restore the original checkbox selection.
        checkbox.checked = selectedPairKeys.has(
            JSON.stringify([pair.de, pair.en])
        );

        checkboxCell.appendChild(checkbox);

        checkbox.addEventListener("change",
            synchronizeAlignmentData);

        const germanCell = document.createElement("td");
        germanCell.textContent = pair.de ?? "";

        const englishCell = document.createElement("td");
        englishCell.textContent = pair.en ?? "";

        makeAlignmentCellEditable(germanCell, index, "de");
        makeAlignmentCellEditable(englishCell, index, "en");

        row.append(
            checkboxCell,
            germanCell,
            englishCell
        );

        tbody.appendChild(row);
    });

    // 6. Restore the German text area.
    hideItems();

    txt_area.value = game.de;

    txt_area.classList.remove("hide");
    txt_area.classList.add("show-grid");

    // 7. Show the translation table and game controls.
    //table.classList.remove("hide");
    //table.classList.add("show-grid");

    divButtons.classList.remove("hide");
    divButtons.classList.add("show-grid");

    btnClear.classList.remove("hide");
    btnClear.classList.add("show-btn");

    // Existing sessions can now be updated through PATCH.
    btnSave.classList.remove("hide");
    btnSave.classList.add("show-btn");

}

async function deleteTreeItem(item, deleteIcon) {
    const gameId = Number(item.dataset.dbId);

    if (!gameId) {
        alert("This tree item has no valid database ID.");
        return;
    }

    // Count descendants before deleting anything.
    const descendants = item.querySelectorAll(
        ".tree-children .tree-item"
    ).length;

    const message = descendants > 0
        ? `Delete this section and all its ${descendants} descendant items, including saved games?\n\nThis action cannot be undone.`
        : "Delete this item and its saved game, if any?\n\nThis action cannot be undone.";

    if (!confirm(message)) return;

    const accessToken = sessionStorage.getItem("access_token");

    if (!accessToken) {
        alert("Your session has expired. Please log in again.");
        return;
    }

    const deleteButton = item.querySelector(":scope > .tree-row .delete-section");

    if (deleteButton) {
        deleteButton.disabled = true;
        deleteIcon.textContent = "hourglass_pause";
        deleteButton.appendChild(deleteIcon);
    }

    try {
        const response = await fetch(
            `${API_BASE_URL}/api/games/${gameId}`,
            {
                method: "DELETE",
                headers: {
                    "Authorization": `Bearer ${accessToken}`
                }
            }
        );

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Unable to delete this item.");
        }

        // Collect the IDs of the item and all its descendants
        // before removing the DOM element.
        const deletedIds = [
            gameId,
            ...Array.from(
                item.querySelectorAll(".tree-item[data-game-id]")
            ).map(child => Number(child.dataset.gameId))
        ];

        // Update the database-record cache.
        deletedIds.forEach(id => savedGamesById.delete(id));

        // If the selected item is inside the deleted subtree,
        // clear the selection.
        if (selectedTreeItem && item.contains(selectedTreeItem)) {
            selectedTreeItem = null;
            selectedGameId = null;
            selectedGameRecord = null;

            btnSave.classList.remove("show-btn");
            btnSave.classList.add("hide");
        }

        // Remove the complete subtree from the visible tree.
        item.remove();

        alert("Tree item deleted successfully.");

    } catch (error) {
        console.error("Tree deletion failed:", error);
        alert(error.message || "Unable to delete this item.");

        // Restore the button if the item is still present.
        if (deleteButton && deleteButton.isConnected) {
            deleteButton.disabled = false;
            deleteIcon.textContent = "delete";
            deleteButton.appendChild(deleteIcon);
        }
    }
}

/* ================================================================
   HIDE ALL SECONDARY UI
   ================================================================ */
function hideItems() {

    txt_area.classList.remove("show-grid");
    txt_area.classList.add("hide");

    translationEditor.classList.remove("show-grid");
    translationEditor.classList.add("hide");

    table.classList.remove("show-grid");
    table.classList.add("hide");

    divBtnProcess.classList.remove("show-grid");
    divBtnProcess.classList.add("hide");

    divBtnStart.classList.remove("show-grid");
    divBtnStart.classList.add("hide");

    divButtons.classList.remove("show-grid");
    divButtons.classList.add("hide");

    btnClear.classList.remove("show-btn");
    btnClear.classList.add("hide");

    btnSave.classList.remove("show-btn");
    btnSave.classList.add("hide");
}

/* ===============================================================
   AUTHENTICATION UI
   =============================================================== */
function showAuthMessage(message, type) {
    authMessage.textContent = message;
    authMessage.className = `auth-message ${type}`;
    authMessage.hidden = false;
}

function clearAuthMessage() {
    authMessage.textContent = "";
    authMessage.className = "auth-message";
    authMessage.hidden = true;
}

// Open authentication overlay
function openLogin() {
    authOverlay.hidden = false;

    loginView.hidden = false;
    registerView.hidden = true;
}

// Open registration view
function openRegister() {
    authOverlay.hidden = false;

    loginView.hidden = true;
    registerView.hidden = false;
}

// Close authentication overlay
function closeAuth() {
    authOverlay.hidden = true;

    loginView.hidden = false;
    registerView.hidden = true;
}

async function openMyGames() {

    if (authState !== "authenticated" || !currentUser) {

        authState = await checkAuthStatus();

    }

    if (authState !== "authenticated") {

        pendingMyGamesNavigation = true;
        openLogin();

        return;
    }
    
    //Loads from Supabase only if not already cached

    // Reuse the icon in buttons
    myGamesLink.innerHTML =
        `<span class="material-symbols-outlined">${hourGlassHTML}</span>`;
    
    const loaded = await loadSavedGamesTree();

    // Reuse the icon in buttons
    myGamesLink.innerHTML = "My Games";


    if (!loaded) {
        return;
    }

    sidebar.classList.toggle("open");

}
 async function checkAuthStatus() {
    // No token means no authenticated session
    if (!sessionStorage.getItem("access_token")) {
        authState = "unauthenticated";
        currentUser = null;
        sidebar.classList.remove("open");

        gamesTreeLoaded = false;
        gamesTreeUserId = null;

        selectedGameId = null;
        selectedTreeItem = null;

        treeEl.replaceChildren();

        savedGamesById.clear();
        selectedGameRecord = null;

        return authState;
    }
    else {
        const accessToken = sessionStorage.getItem("access_token");
        try {
            const response = await fetch(`${API_BASE_URL}/auth/me`, {
                method: "GET",
                headers: {
                    "Authorization": `Bearer ${accessToken}`
                }
            });

            if (!response.ok) {
                throw new Error("Session invalid");
            }

            const user = await response.json();

            // Session is valid
            authState = "authenticated";
            currentUser = user;
            updateAuthNav();

            sessionStorage.setItem("user", JSON.stringify(user));

            return authState;

        } catch (error) {
            // Invalid or expired session
            authState = "unauthenticated";
            currentUser = null;

            sessionStorage.removeItem("access_token");
            sessionStorage.removeItem("refresh_token");
            sessionStorage.removeItem("user");

            gamesTreeLoaded = false;
            gamesTreeUserId = null;

            selectedGameId = null;
            selectedTreeItem = null;

            treeEl.replaceChildren();

            savedGamesById.clear();
            selectedGameRecord = null;

            return authState;

        }
    }
    
}

// ===============================================================
// PLAY SESSION
// ===============================================================

async function launchGame() {

    // Check that a session has been prepared.
    if (!sessionGermanText || !sessionEnglishText) {
        alert("Please load a saved game session first.");
        return;
    }

    // Get the selected vocabulary.
    const selected = [];

    const tbody = table.querySelector("tbody");
    const rows = tbody.querySelectorAll("tr");

    rows.forEach(row => {

        const checkbox = row.querySelector(
            'input[type="checkbox"][data-index]'
        );

        if (!checkbox || !checkbox.checked) {
            return;
        }

        const cells = row.querySelectorAll(":scope > td");

        if (cells.length < 3) {
            return;
        }

        selected.push({
            de: cells[1].textContent.trim(),
            en: cells[2].textContent.trim()
        });
    });

    if (selected.length === 0) {
        alert("Please select at least one word pair before starting the game.");
        return;
    }

    // Preserve the selected vocabulary.
    selectedGamePairs = [...selected];

    try {

        // Send selected pairs to the existing backend endpoint.
        const res = await fetch("/save_pairs", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({
                pairs: selected
            })
        });

        if (!res.ok) {
            throw new Error(`Server returned HTTP ${res.status}`);
        }

        const data = await res.json();

        if (data.status !== "ok") {
            throw new Error("Backend did not confirm saved pairs.");
        }

        // Start the existing Phaser game.
        startGame();

        // Restore the text controls.
        hideItems();

        txt_area.value = sessionGermanText;

        txt_area.classList.remove("hide");
        txt_area.classList.add("show-grid");

        divButtons.classList.remove("hide");
        divButtons.classList.add("show-grid");

        btnClear.classList.remove("hide");
        btnClear.classList.add("show-btn");

        btnSave.classList.remove("show-btn");
        btnSave.classList.add("hide");

    } catch (error) {

        console.error("Unable to start game:", error);

        alert(
            "Unable to start the game.\n\n" +
            "Please check that the backend server is running."
        );
    }
}

// ===============================================================
// LOGIN / LOGOUT
// ===============================================================

loginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearAuthMessage();

    const email = document.getElementById("loginEmail").value.trim();
    const password = document.getElementById("loginPassword").value;

    const submitButton = loginForm.querySelector('button[type="submit"]');

    submitButton.disabled = true;
    submitButton.textContent = "Logging in...";

    try {
        const response = await fetch(`${API_BASE_URL}/auth/login`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ email, password })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Login failed.");
        }

        // Store tokens for subsequent authenticated requests
        sessionStorage.setItem("access_token", data.access_token);
        sessionStorage.setItem("refresh_token", data.refresh_token);

        // Store basic user information
        sessionStorage.setItem("user", JSON.stringify(data.user));

        // Update authentication state immediately
        authState = "authenticated";
        currentUser = data.user;

        updateAuthNav();

        closeAuth();
        loginForm.reset();

        pendingMyGamesNavigation = false;
        await openMyGames();

    } catch (error) {
        showAuthMessage(error.message || "Unable to connect to the server.", "error");

    } finally {
        submitButton.disabled = false;
        submitButton.textContent = "Log in";
    }
});

authNavLink.addEventListener("click", async (event) => {
    event.preventDefault();

    // If authenticated, log out.
    if (authState === "authenticated") {

        sessionStorage.removeItem("access_token");
        sessionStorage.removeItem("refresh_token");
        sessionStorage.removeItem("user");

        authState = "unauthenticated";
        currentUser = null;

        // Close and clear My Games.
        sidebar.classList.remove("open");
        treeEl.replaceChildren();

        // Reset tree/session selection.
        selectedGameId = null;
        selectedTreeItem = null;

        // Reset tree cache, if you implemented it.
        gamesTreeLoaded = false;
        gamesTreeUserId = null;

        savedGamesById.clear();
        selectedGameRecord = null;

        updateAuthNav();

        hideItems();

        txt_area.value = "";
        txt_area.placeholder = "Paste text here..."
        txt_area.classList.remove("hide");
        txt_area.classList.add("show-grid");
        txt_area.focus();

        btnClear.classList.remove("hide");
        btnClear.classList.add("show-btn");

        divBtnStart.classList.remove("hide");
        divBtnStart.classList.add("show-grid");

        resetGame();

        return;
    }

    // If not authenticated, open the login panel.
    openLogin();
});
function updateAuthNav() {
    if (authState === "authenticated") {
        authNavLink.textContent = "Log out";
        authNavLink.setAttribute("aria-label", "Log out");
    } else {
        authNavLink.textContent = "Log in";
        authNavLink.setAttribute("aria-label", "Log in");
    }
}

// ===============================================================
// REGISTER
// ===============================================================

registerForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    clearAuthMessage();

    const email = document.getElementById("registerEmail").value.trim();
    const password = document.getElementById("registerPassword").value;
    const confirmPassword = document.getElementById("confirmPassword").value;

    if (password !== confirmPassword) {
        showAuthMessage("The passwords do not match.", "error");
        return;
    }

    const submitButton = registerForm.querySelector('button[type="submit"]');

    submitButton.disabled = true;
    submitButton.textContent = "Creating account...";

    try {
        const response = await fetch(`${API_BASE_URL}/auth/register`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ email, password })
        });

        const data = await response.json();

        if (!response.ok) {
            throw new Error(data.detail || "Registration failed.");
        }

        registerForm.reset();

        // Switch to login after successful registration
        openLogin();

        showAuthMessage(
            "Registration successful! You can now log in.",
            "success"
        );

    } catch (error) {
        showAuthMessage(error.message || "Unable to connect to the server.", "error");

    } finally {
        submitButton.disabled = false;
        submitButton.textContent = "Create account";
    }
});

// ===============================================================
// EVENT LISTENERS
// ===============================================================
// My Games -> Login
myGamesLink.addEventListener("click", async (event) => {
    event.preventDefault();
    openMyGames();
});
// Login -> Register
showRegisterButton.addEventListener("click", () => {
    openRegister();
});
// Register -> Login
showLoginButton.addEventListener("click", () => {
    openLogin();
});
// Back to application from Login
authBackButton.addEventListener("click", () => {
    closeAuth();
});
// Back to application from Register
authBackRegisterButton.addEventListener("click", () => {
    closeAuth();
});
// Check authentication when the app starts
document.addEventListener("click", async () => {
    
});
// Align the content of the textarea and the variable
translationEditor.addEventListener("input", () => {
    translation = translationEditor.value;
    sessionEnglishText = translationEditor.value;
});
