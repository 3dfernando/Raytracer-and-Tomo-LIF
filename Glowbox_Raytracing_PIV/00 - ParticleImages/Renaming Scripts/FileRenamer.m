clear; clc; close all;

OriginFolder = 'Y:\EXPERIMENT-FISHTANK\03 - Tomography Algorithm Development\01 - Raytracing\10 - Gitlab\Glowbox_Raytracing_PIV\00 - ParticleImages\20000 Particles';

Pattern = 'Render_Frame_<frame_orig>_Camera_<camera_orig>.bmp';
Pattern_Dest = 'Camera_<frame>_<image>.bmp';

%First creates the folder if not already there
TargetFolder = fullfile(OriginFolder,'Originals');
if ~exist(TargetFolder,'dir')
    mkdir(TargetFolder)
end


N=5;

for img=1:N    
    for c=1:4
        f_orig_a=2*(img-1)+1;
        f_orig_b=2*(img-1)+2;

        File_Orig_a=strrep(Pattern, '<frame_orig>', num2str(f_orig_a));
        File_Orig_b=strrep(Pattern, '<frame_orig>', num2str(f_orig_b));

        File_Orig_a=strrep(File_Orig_a,'<camera_orig>',num2str(c-1));
        File_Orig_b=strrep(File_Orig_b,'<camera_orig>',num2str(c-1));

        File_Dest_a=strrep(Pattern_Dest,'<frame>', [num2str(c) 'a']);
        File_Dest_b=strrep(Pattern_Dest,'<frame>', [num2str(c) 'b']);

        File_Dest_a=strrep(File_Dest_a,'<image>',num2str(img));
        File_Dest_b=strrep(File_Dest_b,'<image>',num2str(img));

        disp([File_Orig_a '->' File_Dest_a])
        disp([File_Orig_b '->' File_Dest_b])

        copyfile(fullfile(OriginFolder, File_Orig_a), fullfile(TargetFolder,File_Dest_a));
        copyfile(fullfile(OriginFolder, File_Orig_b), fullfile(TargetFolder,File_Dest_b));
    end
end




