// Lightweight Windows entry point. Uses the installed ALPR interpreter, not bundled ML.
using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Text;
using System.Windows.Forms;
using Microsoft.Win32;
using System.Security.Principal;
using System.Security.Cryptography;

class ALPRWorkerLauncher {
    static string Quote(string s) {
        var b=new StringBuilder("\"");int slash=0;
        foreach(char c in s) {
            if(c=='\\') { slash++;continue; }
            b.Append('\\',c=='"' ? slash*2+1 : slash);b.Append(c);slash=0;
        }
        b.Append('\\',slash*2);b.Append('"');return b.ToString();
    }
    static string Repo = Path.GetFullPath(AppDomain.CurrentDomain.BaseDirectory);
    static string State = Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "ALPR_Worker");
    static int ConfigureNetwork(string[] args) {
        int pi=Array.IndexOf(args,"--program"),po=Array.IndexOf(args,"--port"),port;
        if(pi<0 || po<0 || pi+1>=args.Length || po+1>=args.Length || !Int32.TryParse(args[po+1],out port) || port<1024 || port>65535)
            throw new Exception("Nieprawidłowa konfiguracja portu Workera.");
        string program=Path.GetFullPath(args[pi+1]);string filename=Path.GetFileName(program).ToLowerInvariant();
        if(!File.Exists(program) || (filename!="python.exe" && filename!="pythonw.exe"))throw new Exception("Nie znaleziono interpretera Workera.");
        bool elevated=new WindowsPrincipal(WindowsIdentity.GetCurrent()).IsInRole(WindowsBuiltInRole.Administrator);
        bool approved=Array.IndexOf(args,"--network-approved")>=0;
        if(!elevated || !approved) {
            if(MessageBox.Show("Zezwolić na połączenia w prywatnej sieci lokalnej?\n\nProgram: "+program+"\nTCP "+port+" — połączenie ALPR\nUDP 5353 — wykrywanie komputerów\nŹródła: wyłącznie lokalna podsieć.\n\nNie zmieniamy profilu sieci ani ustawień routera. Zaufanie i zgody GPU nadal są wymagane. Windows poprosi jednorazowo o zgodę administratora.","Dostęp Workera w sieci prywatnej",MessageBoxButtons.OKCancel,MessageBoxIcon.Information)!=DialogResult.OK)return 2;
        }
        if(!elevated) {
            var start=new ProcessStartInfo(System.Reflection.Assembly.GetExecutingAssembly().Location,
                "--configure-network --network-approved --program "+Quote(program)+" --port "+port) { UseShellExecute=true,Verb="runas",WorkingDirectory=Repo };
            using(var child=Process.Start(start)) { child.WaitForExit();return child.ExitCode; }
        }
        string id;
        using(var sha=SHA256.Create())id=BitConverter.ToString(sha.ComputeHash(Encoding.UTF8.GetBytes(program.ToLowerInvariant()))).Replace("-","").Substring(0,12);
        dynamic policy=Activator.CreateInstance(Type.GetTypeFromProgID("HNetCfg.FwPolicy2"));
        var added=new List<string>();
        try {
            foreach(var pair in new[]{new[]{6,port},new[]{17,5353}}) {
                string name="ALPR Worker "+id+" "+pair[0]+"/"+pair[1]+" Private";
                dynamic existing=null;
                try { existing=policy.Rules.Item(name); } catch(System.Runtime.InteropServices.COMException) { }
                if(existing!=null) {
                    if(!String.Equals((string)existing.ApplicationName,program,StringComparison.OrdinalIgnoreCase) ||
                       (int)existing.Protocol!=pair[0] || (string)existing.LocalPorts!=pair[1].ToString() ||
                       (int)existing.Profiles!=2 || (int)existing.Action!=1 || (int)existing.Direction!=1 ||
                       !String.Equals((string)existing.RemoteAddresses,"LocalSubnet",StringComparison.OrdinalIgnoreCase) || !(bool)existing.Enabled)
                        throw new Exception("Istniejąca reguła "+name+" ma inne ustawienia. Nie została nadpisana.");
                    continue;
                }
                dynamic rule=Activator.CreateInstance(Type.GetTypeFromProgID("HNetCfg.FWRule"));
                rule.Name=name;rule.Description="Jawnie zatwierdzony dostęp ALPR: tylko program, port i prywatna lokalna podsieć.";
                rule.ApplicationName=program;rule.Protocol=pair[0];rule.LocalPorts=pair[1].ToString();
                rule.Direction=1;rule.Profiles=2;rule.RemoteAddresses="LocalSubnet";rule.Action=1;rule.Enabled=true;rule.EdgeTraversal=false;
                policy.Rules.Add(rule);added.Add(name);
            }
        } catch { foreach(string name in added)policy.Rules.Remove(name);throw; }
        MessageBox.Show("Reguły ALPR dla sieci prywatnej są gotowe. Wykrywanie odświeży się automatycznie. Zwykły start Workera nie wymaga administratora.","ALPR Worker",MessageBoxButtons.OK,MessageBoxIcon.Information);
        return 0;
    }
    static string Run(string exe, string args, out int code) {
        var info = new ProcessStartInfo(exe,args) { WorkingDirectory=Repo, UseShellExecute=false,
            CreateNoWindow=true, RedirectStandardOutput=true, RedirectStandardError=true,
            StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8 };
        info.EnvironmentVariables["PYTHONUTF8"]="1";
        using(var p=Process.Start(info)) {
            var output=p.StandardOutput.ReadToEndAsync();var error=p.StandardError.ReadToEndAsync();
            bool updating=args.Contains("apply_worker_update.py");
            if(!p.WaitForExit(updating ? 120000 : 20000)) {
                if(!updating)p.Kill();code=1;
                return updating ? "Aktualizacja nadal pracuje. Nie uruchamiaj ALPR; sprawdź jej proces i kopię zapasową przed ponowieniem." : "Interpreter nie odpowiedział w ciągu 20 s.";
            }
            code=p.ExitCode;return output.Result+error.Result;
        }
    }
    static IEnumerable<string> Candidates() {
        string saved=Path.Combine(State,"interpreter.txt");
        if(File.Exists(saved)) yield return File.ReadAllText(saved).Trim();
        foreach(string name in new[]{".venv","venv"})yield return Path.Combine(Repo,name,"Scripts","python.exe");
        foreach(RegistryHive hive in new[]{RegistryHive.CurrentUser,RegistryHive.LocalMachine})
        foreach(RegistryView view in new[]{RegistryView.Registry64,RegistryView.Registry32}) {
            using(var h=RegistryKey.OpenBaseKey(hive,view))
            using(var versions=h.OpenSubKey(@"Software\Python\PythonCore")) {
                if(versions==null) continue;
                var names=versions.GetSubKeyNames();Array.Sort(names);Array.Reverse(names);
                foreach(string n in names)using(var k=versions.OpenSubKey(n+@"\InstallPath")) {
                    if(k==null)continue;string path=k.GetValue("ExecutablePath") as string;
                    if(String.IsNullOrEmpty(path))path=Path.Combine(k.GetValue("") as string ?? "","python.exe");
                    yield return path;
                }
            }
        }
        foreach(string part in (Environment.GetEnvironmentVariable("PATH") ?? "").Split(';'))
            if(!part.Contains("WindowsApps") && part.Length>0)yield return Path.Combine(part,"python.exe");
    }
    static string ChoosePython(bool installing) {
        string last="Nie znaleziono środowiska Python ALPR.";var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        foreach(string path in Candidates()) {
            if(!File.Exists(path) || !seen.Add(path))continue;
            try {
                int result;
                string arguments=installing ? "-c \"import sys,psutil; print(sys.executable)\"" : Quote(Path.Combine(Repo,"worker.py"))+" launcher-check";
                last=Run(path,arguments,out result);
                if(result==0) { File.WriteAllText(Path.Combine(State,"launcher-probe.log"),last,Encoding.UTF8);return path; }
            } catch(Exception e) { last=e.Message; }
        }
        throw new Exception("Nie znaleziono zgodnego środowiska ALPR. Nie instalowano ani nie zmieniano bibliotek.\n\n"+last);
    }
    static void InstallPackage() {
        string package=Repo;
        if(!File.Exists(Path.Combine(package,"manifest.json")) || !Directory.Exists(Path.Combine(package,"payload")))
            throw new Exception("Umieść ALPR_Worker.exe w katalogu ALPR Desktop, obok worker.py.");
        using(var dialog=new FolderBrowserDialog()) {
            dialog.Description="Wskaż istniejący katalog ALPR Desktop zawierający main.py. Aktualizacja zachowa Workspace, modele i parowanie.";
            string home=Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
            foreach(string candidate in new[]{Path.Combine(home,@"ALPR\start4"),Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.Desktop),@"dyplom\start4")})
                if(File.Exists(Path.Combine(candidate,"main.py"))) { dialog.SelectedPath=candidate;break; }
            if(dialog.ShowDialog()!=DialogResult.OK)throw new OperationCanceledException();
            Repo=Path.GetFullPath(dialog.SelectedPath);
        }
        if(!File.Exists(Path.Combine(Repo,"main.py")))throw new Exception("Wybrany folder nie zawiera main.py ALPR Desktop.");
        if(MessageBox.Show("Zaktualizować Worker w:\n"+Repo+"?\n\nZostanie zachowana kopia zastępowanych plików. Zakończ aktywne treningi i zamknij główny Desktop. Zapisz ustawienia panelu Workera; instalator zamknie jego zasobnik i na chwilę zatrzyma nasłuch. Modele, dane i parowanie pozostają bez zmian.","Aktualizacja ALPR Worker",MessageBoxButtons.OKCancel,MessageBoxIcon.Information)!=DialogResult.OK)
            throw new OperationCanceledException();
        string python=ChoosePython(true);int code;
        if(File.Exists(Path.Combine(Repo,"worker.py")))Run(python,Quote(Path.Combine(Repo,"worker.py"))+" stop",out code);
        for(int i=0;i<60 && File.Exists(Path.Combine(State,"daemon.json"));i++)System.Threading.Thread.Sleep(250);
        string result=Run(python,Quote(Path.Combine(package,"apply_worker_update.py"))+" --package "+Quote(package)+" --repo "+Quote(Repo)+" --apply",out code);
        File.WriteAllText(Path.Combine(State,"last-update.log"),result,Encoding.UTF8);
        if(code!=0)throw new Exception("Aktualizacja nie została potwierdzona. Sprawdź komunikat poniżej; lokalne zmiany nie są nadpisywane bez kontroli.\n\n"+result);
    }
    [STAThread] static int Main(string[] args) {
        Application.EnableVisualStyles();Directory.CreateDirectory(State);
        try {
            if(Array.IndexOf(args,"--configure-network")>=0)return ConfigureNetwork(args);
            if(!File.Exists(Path.Combine(Repo,"worker.py")))InstallPackage();
            string python=ChoosePython(false);string last=File.ReadAllText(Path.Combine(State,"launcher-probe.log"));
            File.WriteAllText(Path.Combine(State,"interpreter.txt"),python,Encoding.UTF8);
            File.WriteAllText(Path.Combine(State,"launcher.log"),DateTimeOffset.Now+"\n"+Repo+"\n"+last,Encoding.UTF8);
            if(Array.IndexOf(args,"--check")>=0)return 0;
            int code;string outcome=Run(python,Quote(Path.Combine(Repo,"worker.py"))+" launch",out code);
            if(code!=0)throw new Exception("Nie uruchomiono Workera.\n"+outcome);
            return 0;
        } catch(OperationCanceledException) { return 2;
        } catch(Exception e) {
            File.WriteAllText(Path.Combine(State,"launcher-error.log"),e.ToString(),Encoding.UTF8);
            if(Array.IndexOf(args,"--check")<0)MessageBox.Show(e.Message,"ALPR Worker",MessageBoxButtons.OK,MessageBoxIcon.Error);
            return 1;
        }
    }
}
