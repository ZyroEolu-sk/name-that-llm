"""Notify the user on Windows after the whole boosting campaign releases its execution lock."""
import argparse,base64,fcntl,json,os,subprocess,time
from pathlib import Path
from datetime import datetime,timezone
from xml.sax.saxutils import escape
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/llm_boosting_v1'

def save(value):
    value.update(pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat())
    tmp=OUT/'notification_state.tmp';tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(OUT/'notification_state.json')

def toast(title, message):
    xml = '<toast><visual><binding template="ToastGeneric"><text>' + escape(title) + '</text><text>' + escape(message) + '</text></binding></visual></toast>'
    encoded_xml = base64.b64encode(xml.encode('utf-8')).decode()
    script = "$ErrorActionPreference = 'Stop'\n[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] > $null\n[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] > $null\n$doc = New-Object Windows.Data.Xml.Dom.XmlDocument\n$doc.LoadXml([Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('" + encoded_xml + "')))\n$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)\n[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier('Microsoft.Windows.PowerShell').Show($toast)\nWrite-Output 'SHOW_OK'\n"
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-EncodedCommand', base64.b64encode(script.encode('utf-16le')).decode()], capture_output=True, timeout=25)
    if result.returncode or b'SHOW_OK' not in result.stdout:
        raise RuntimeError(result.stderr.decode('cp850', errors='replace')[-1800:])

def unlocked():
    with (OUT/'execution.lock').open('a') as f:
        try:fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        except BlockingIOError:return False
        return True

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--test',action='store_true');args=parser.parse_args()
    if args.test:
        toast('Aviso de boosting activado','Te avisaré cuando termine la campaña completa para que puedas pasar a Solar Filament.')
        print('Windows accepted activation notification',flush=True);return
    with (OUT/'notification.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=OUT/'notification_state.json'
        if path.exists() and json.loads(path.read_text()).get('status')=='sent':return
        missing=0
        while True:
            state=json.loads((OUT/'state.json').read_text())
            phase=state.get('phase');ready=unlocked()
            try:os.kill(state['pid'],0);alive=True
            except ProcessLookupError:alive=False
            missing=missing+1 if not alive else 0
            title=message=None
            if phase=='complete' and ready and (OUT/'final_audit.json').exists():
                audit=json.loads((OUT/'final_audit.json').read_text())
                if audit.get('passed'):
                    result=json.loads((OUT/'results.json').read_text());scores=result['holdout']
                    title='Boosting terminado: puedes pasar a Solar Filament'
                    message=f"Campaña completa. Reserva local: boosting {scores['boost_selected']['accuracy']:.2%}, promedio {scores['independent_selected']['accuracy']:.2%}. El proceso ha liberado la GPU; puedes preparar Solar Filament."
            elif ready and (phase=='failed' or missing>=2):
                title='Boosting detenido: revisar antes de Solar Filament'
                message='La campaña se ha detenido sin completar. Revisa outputs/llm_boosting_v1/state.json; no hay resultado final confirmado.'
            if title:
                try:toast(title,message)
                except Exception as exc:save(dict(status='delivery_failed_retrying',error=repr(exc),phase=phase));time.sleep(30);continue
                save(dict(status='sent',campaign_phase=phase,title=title,message=message));print('NOTIFICATION_SENT',title,flush=True);return
            save(dict(status='watching',campaign_phase=phase,campaign_pid=state.get('pid')))
            time.sleep(30)

if __name__=='__main__':main()
