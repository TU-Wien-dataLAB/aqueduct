'use strict';
// Access rules in the admin: each rule row on a model or MCP server shows only the picker of
// its "Applies to" type.
{
    function showPicker(row) {
        const type = row.querySelector('select[name$="-subject_type"]');
        if (!type) {
            return;
        }
        for (const picker of row.querySelectorAll('.aq-subject-picker')) {
            picker.hidden = picker.dataset.subject !== type.value;
        }
    }

    document.addEventListener('change', (event) => {
        if (event.target.matches('.aq-access-rules select[name$="-subject_type"]')) {
            showPicker(event.target.closest('tr'));
        }
    });
    document.addEventListener('formset:added', (event) => showPicker(event.target));
    document.addEventListener('DOMContentLoaded', () => {
        document.querySelectorAll('.aq-access-rules tr.form-row').forEach(showPicker);
    });
}
