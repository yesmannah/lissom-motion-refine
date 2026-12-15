// "Lissom Motion Refine.exe": starts the program with the Python and Blender that sit next to it.
// Built by tools/make_dist.py with the C# compiler that is part of Windows.
using System;
using System.Diagnostics;
using System.IO;
using System.Reflection;
using System.Text;
using System.Windows.Forms;

[assembly: AssemblyTitle("Lissom Motion Refine")]
[assembly: AssemblyProduct("Lissom Motion Refine")]
[assembly: AssemblyVersion("@VERSION@.0")]
[assembly: AssemblyFileVersion("@VERSION@.0")]

static class Launcher
{
    // Quotes one argument the way the Windows command line expects it.
    static string Quote(string a)
    {
        if (a.Length > 0 && a.IndexOfAny(new[] { ' ', '\t', '"' }) < 0)
            return a;
        var s = new StringBuilder("\"");
        int slashes = 0;
        foreach (char c in a)
        {
            if (c == '\\') { slashes++; continue; }
            if (c == '"') { s.Append('\\', slashes * 2 + 1); s.Append('"'); }
            else { s.Append('\\', slashes); s.Append(c); }
            slashes = 0;
        }
        s.Append('\\', slashes * 2);
        s.Append('"');
        return s.ToString();
    }

    [STAThread]
    static int Main(string[] args)
    {
        string here = AppDomain.CurrentDomain.BaseDirectory;
        string pyw = Path.Combine(here, "python", "pythonw.exe");
        string gui = Path.Combine(here, "app", "gui.py");
        if (!File.Exists(pyw) || !File.Exists(gui))
        {
            MessageBox.Show("The python and app folders must be next to this file.\n" +
                            "Unpack the whole folder before starting.",
                            "Lissom Motion Refine", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        var line = new StringBuilder(Quote(gui));
        foreach (string a in args)
            line.Append(' ').Append(Quote(a));
        var p = new ProcessStartInfo(pyw, line.ToString());
        p.UseShellExecute = false;
        // Use only what is in this folder, whatever else is installed on the PC.
        p.EnvironmentVariables.Remove("PYTHONHOME");
        p.EnvironmentVariables.Remove("PYTHONPATH");
        p.EnvironmentVariables["PYTHONNOUSERSITE"] = "1";
        p.EnvironmentVariables["BLENDER_EXE"] = Path.Combine(here, "blender", "blender.exe");
        p.EnvironmentVariables["MOCAP_REFINE_PYTHON"] = Path.Combine(here, "python", "python.exe");
        try
        {
            Process.Start(p);
        }
        catch (Exception e)
        {
            MessageBox.Show("The program could not be started.\n" + e.Message,
                            "Lissom Motion Refine", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }
}
