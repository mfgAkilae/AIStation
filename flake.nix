{
  description = "AI Station — Unified local AI station for Qwen4, GLM-5.3/Steam 320B, Qwen3.8, Gemma 4, Inkling 2 Mini & local GGUFs (NixOS FHS environment for CUDA, Vulkan & AMD HIP)";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
      };

      pythonEnv = pkgs.python312.withPackages (ps: [
        ps.psutil
      ]);

      aiStationSrc = pkgs.stdenvNoCC.mkDerivation {
        pname = "ai-station-src";
        version = "2.7.1-rc.2";
        src = pkgs.lib.cleanSourceWith {
          src = ./.;
          filter = path: type:
            let
              base = baseNameOf (toString path);
            in
            !(builtins.elem base [
              ".git"
              ".build"
              "dist"
              "__pycache__"
              ".pytest_cache"
            ]);
        };
        dontBuild = true;
        installPhase = ''
          mkdir -p "$out/share/ai-station"
          cp -r run-station.py ai_station tools "$out/share/ai-station/"
        '';
      };

      runScript = pkgs.writeShellScript "ai-station-run" ''
        export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        export XDG_DATA_DIRS="/run/opengl-driver/share:''${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
        exec "${pythonEnv}/bin/python3" "${aiStationSrc}/share/ai-station/run-station.py" "$@"
      '';

      aiStationFhs = pkgs.buildFHSEnv {
        name = "ai-station";
        targetPkgs = p: with p; [
          pythonEnv
          stdenv.cc.cc.lib
          glibc
          zlib
          vulkan-loader
          libglvnd
          ocl-icd
          mesa
          libdrm
          numactl
          pciutils
          libxml2
          ncurses
          openssl
          libffi
          expat
          elfutils
          zstd
          xz
          bzip2
          curl
          iproute2
          libsecret
          xdg-utils
        ];
        profile = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib:/run/opengl-driver-32/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
          export XDG_DATA_DIRS="/run/opengl-driver/share:''${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
        '';
        runScript = "${runScript}";
        meta = with pkgs.lib; {
          description = "Unified local AI station across Basalt, Strata (AMD HIP/CUDA), q27, and llama.cpp (CUDA/Vulkan/ROCm)";
          homepage = "https://github.com/mfgAkilae/AIStation";
          license = licenses.mit;
          platforms = [ "x86_64-linux" ];
          mainProgram = "ai-station";
        };
      };
    in
    {
      packages.${system} = {
        default = aiStationFhs;
        ai-station = aiStationFhs;
      };

      apps.${system}.default = {
        type = "app";
        program = "${aiStationFhs}/bin/ai-station";
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = [
          pythonEnv
          pkgs.squashfsTools
          pkgs.vulkan-loader
          pkgs.pciutils
        ];
        shellHook = ''
          export LD_LIBRARY_PATH="/run/opengl-driver/lib''${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        '';
      };
    };
}
