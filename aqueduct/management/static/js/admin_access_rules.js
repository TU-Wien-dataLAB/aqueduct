'use strict';
// Access rules in the admin.
// - Each rule row on a model or MCP server shows only the picker of its "Applies to" type.
// - A saved rule gets a Delete button in place of Django's "Delete?" checkbox: it marks the
//   rule, which is deleted when the page is saved, and turns into Undo.
{
    const TABLES = '.aq-access-rules, .aq-subject-rules';

    function showPicker(row) {
        const type = row.querySelector('select[name$="-subject_type"]');
        if (!type) {
            return;
        }
        for (const picker of row.querySelectorAll('.aq-subject-picker')) {
            picker.hidden = picker.dataset.subject !== type.value;
        }
    }

    function addDeleteButton(checkbox) {
        const row = checkbox.closest('tr');
        const button = document.createElement('button');
        button.type = 'button';
        button.className = 'aq-delete-rule';
        const note = document.createElement('span');
        note.className = 'aq-delete-note';
        note.textContent = 'Deleted when you save';
        const sync = () => {
            row.classList.toggle('aq-rule-deleted', checkbox.checked);
            button.textContent = checkbox.checked ? 'Undo' : 'Delete';
            note.hidden = !checkbox.checked;
        };
        button.addEventListener('click', () => {
            checkbox.checked = !checkbox.checked;
            sync();
        });
        checkbox.hidden = true;
        checkbox.after(button, note);
        sync();
    }

    document.addEventListener('change', (event) => {
        if (event.target.matches('.aq-access-rules select[name$="-subject_type"]')) {
            showPicker(event.target.closest('tr'));
        }
    });
    document.addEventListener('formset:added', (event) => showPicker(event.target));
    document.addEventListener('DOMContentLoaded', () => {
        document.querySelectorAll('.aq-access-rules tr.form-row').forEach(showPicker);
        for (const table of document.querySelectorAll(TABLES)) {
            table.querySelectorAll('td.delete input[type="checkbox"]').forEach(addDeleteButton);
            const header = table.querySelector('thead th:last-child');
            if (header) {
                header.textContent = '';
            }
        }
    });
}
