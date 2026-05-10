"""
Zaganjalnik za pydeax-app GUI.

Trije načini, kako poženete to skripto:

1. **Dvoklik na to datoteko** v File Explorerju (če imate Python privzeto
   povezan z .py datotekami).

2. **PowerShell / CMD**:
       python "A:\\OneDrive - Univerza v Ljubljani\\Claude Cowork projekti\\DEA\\DEA software\\zazeni_aplikacijo.py"

3. **Spyder** — odprite to datoteko in pritisnite F5 (Run).
   POMEMBNO: če Spyder javi napako "QApplication already exists" ali se
   GUI takoj zapre, je razlog Spyderjev IPython kernel (ima svoj Qt
   event-loop).  Naredite eno od naslednjih:
     a) v Spyderju: Tools → Preferences → IPython console → Graphics →
        Backend = "Qt5" ali "Qt"  (NE "Inline"), potem Restart kernel,
        nato F5.
     b) Poženite skripto iz Anaconda Prompt-a / PowerShell-a (točka 2).
     c) Uporabite ukaz `pydeax-app` neposredno v ukazni vrstici.

Aplikacija je na voljo tudi prek konzolnega ukaza, ki ga ustvari
namestitev paketa:

    pydeax-app
"""

import sys


def main():
    # Spyder-friendly: če že obstaja QApplication, ne ustvarimo druge
    try:
        from PySide6.QtWidgets import QApplication
        from PySide6.QtGui import QFont
    except ImportError:
        print("PySide6 ni nameščen. Namestite z:")
        print('   pip install -e ".[all,dev]"')
        sys.exit(1)

    from pydeax.app.main import MainWindow

    app = QApplication.instance()
    created_app = False
    if app is None:
        app = QApplication(sys.argv)
        app.setStyle("Fusion")
        f = QFont(); f.setPointSize(10)
        app.setFont(f)
        created_app = True

    win = MainWindow()
    win.show()

    if created_app:
        # Samostojni zagon — vstopi v event-loop
        sys.exit(app.exec())
    else:
        # Spyder že ima event-loop; obdrži referenco, da okno ne zapre
        global _pydeax_window
        _pydeax_window = win
        print("Aplikacija je odprta. Zaprite okno za izhod.")


if __name__ == "__main__":
    main()
