clear; clc; close all;

OriginFolder = 'Y:\EXPERIMENT-FISHTANK\03 - Tomography Algorithm Development\01 - Raytracing\10 - Gitlab\Glowbox_Raytracing_PIV\00 - ParticleImages\20000 Particles';

Pattern = 'Render_Frame_<frame_orig>_Camera_<camera_orig>.bmp';
Pattern_Dest = 'Camera_<frame>_<image>.bmp';

%First creates the folder if not already there
TargetFolder = fullfile(OriginFolder,'Originals_Continuous');
if ~exist(TargetFolder,'dir')
    mkdir(TargetFolder)
end

N=10;

for img=1:N    
    for c=1:4
        f_orig_a=img;

        File_Orig_a{c}=strrep(Pattern, '<frame_orig>', num2str(f_orig_a));
        File_Orig_a{c}=strrep(File_Orig_a{c},'<camera_orig>',num2str(c-1));

        File_Dest_a{c}=strrep(Pattern_Dest,'<frame>', [num2str(c) 'a']);
        File_Dest_a{c}=strrep(File_Dest_a{c},'<image>',num2str(img));
    end

    I1a=imread(fullfile(OriginFolder,File_Orig_a{1}));
    I2a=imread(fullfile(OriginFolder,File_Orig_a{2}));
    imwrite(I1a,fullfile(TargetFolder,File_Dest_a{1}));
    imwrite(I2a,fullfile(TargetFolder,File_Dest_a{2}));

    I3a=imread(fullfile(OriginFolder,File_Orig_a{3}));
    I4a=imread(fullfile(OriginFolder,File_Orig_a{4}));
    imwrite(I3a,fullfile(TargetFolder,File_Dest_a{3}));
    imwrite(I4a,fullfile(TargetFolder,File_Dest_a{4}));

    disp(img)
end




