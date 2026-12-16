from django.db import migrations, models


def set_workspace_kind(apps, schema_editor):
    Token = apps.get_model("management", "Token")
    Token.objects.filter(service_account__isnull=False).update(kind="workspace")


class Migration(migrations.Migration):

    dependencies = [
        ('management', '0016_daily_usage'),
    ]

    operations = [
        migrations.AddField(
            model_name='token',
            name='kind',
            field=models.CharField(choices=[('user', 'User'), ('workspace', 'Workspace'), ('service', 'Service')], default='user', editable=False, help_text="Set on save: workspace for a service account's key.", max_length=16),
        ),
        migrations.RunPython(set_workspace_kind, migrations.RunPython.noop),
        migrations.AddConstraint(
            model_name='token',
            constraint=models.CheckConstraint(condition=models.Q(models.Q(('kind', 'workspace'), ('service_account__isnull', False)), models.Q(models.Q(('kind', 'workspace'), _negated=True), ('service_account__isnull', True)), _connector='OR'), name='token_kind_matches_service_account'),
        ),
    ]
